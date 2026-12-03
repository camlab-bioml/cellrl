import os
import warnings
import pandas as pd

from cellrl.dm.cluster_umap import cluster_umap as _cluster_umap
from cellrl.dm.create_pseudobulk import create_pseudobulk
from cellrl.dm.get_deg import get_deg
from cellrl.dm.preprocess_cellxgene import preprocess_cellxgene
from cellrl.dm.sample_rw_groups import random_walk
from cellrl.cellrl.prompts import create_cell_type_prompt


class CellRL:
    """
    Core CellRL data container.

    Loads shared inputs once and exposes methods for preprocessing, clustering,
    pseudobulk computation, and prompt generation used by downstream classes.

    Parameters
    ----------
    adata       : AnnData (currently only officially supports from cellxgene)
    tissue      : str           — e.g. "blood"
    species     : str
    verbose     : bool
    output_dir  : str | None
        Base output directory. If set, preprocess_cellxgene writes to
        {output_dir}/preprocess and cluster_umap writes to
        {output_dir}/cluster. Per-method output_dir overrides this.
    """

    def __init__(
        self,
        adata,
        tissue,
        species="human",
        verbose=False,
        output_dir=None,
    ):
        self.adata = adata
        self.tissue = tissue
        self.species = species
        self.verbose = verbose
        self.output_dir = output_dir
        self.clustering_tracker = None   # pd.DataFrame; one col per obs_col/cluster_key
        self.deg_tracker = {}            # {obs_col: deg_df}  — all genes
        self.deg_tracker_pc = {}         # {obs_col: deg_df}  — protein-coding genes only
        self.pseudobulk_tracker = {}     # {obs_col: pseudobulk_ranks}

    def create_pseudobulk(self, obs_col):
        """Compute pseudobulk ranks grouped by obs_col.

        Stores result in self.pseudobulk_tracker[obs_col].

        """
        pb = create_pseudobulk(
            self.adata, groupby=obs_col,
        )
        self.pseudobulk_tracker[obs_col] = pb["ranks"]
        return self

    def compute_deg_trackers(self, min_cell_type_n, silence_warning=False):
        """Compute DEG trackers for all obs_cols in clustering_tracker.

        Populates self.deg_tracker (all genes ranked) and, if adata.var
        contains 'feature_type', self.deg_tracker_pc (protein-coding genes
        only, filtered per cluster from the full ranking).

        DEGs are ranked across all genes; slicing to top-k happens at
        prompt generation time via create_prompt_df_all_clusters.

        Parameters
        ----------
        min_cell_type_n : int
            Minimum number of cells required for a group to be included.
        silence_warning : bool
            If True, don't warn when adata.var['feature_type'] is missing.
        """
        for obs_col in self.clustering_tracker.columns:
            self.deg_tracker[obs_col] = get_deg(
                self.adata,
                obs_col=obs_col,
                min_cell_type_n=min_cell_type_n,
            )

        if "feature_type" not in self.adata.var.columns:
            if not silence_warning:
                warnings.warn(
                    "adata.var['feature_type'] not found; only all-gene DEGs are available. "
                    "Protein-coding genes are recommended: add a gene type column "
                    "adata.var['feature_type'] (e.g. 'protein_coding'). "
                    "Set silence_warning=True (or --silence_warning) to no longer see this message."
                )
            return self

        pc_genes = set(
            self.adata.var.index[
                self.adata.var["feature_type"].str.contains(
                    r'IG_.*_gene|TR_.*_gene|protein_coding', na=False
                )
            ]
        )

        for obs_col, deg_df in self.deg_tracker.items():
            self.deg_tracker_pc[obs_col] = deg_df.apply(
                lambda col: col[col.isin(pc_genes)].reset_index(drop=True)
            )

        return self

    def preprocess_cellxgene(self, output_dir=None, save_adata=False, max_pct_mito=100):
        """See utils.dm.preprocess_cellxgene for full documentation."""
        out = output_dir or (
            os.path.join(self.output_dir, "preprocess") if self.output_dir else None
        )
        self.adata = preprocess_cellxgene(
            self.adata,
            verbose=self.verbose,
            output_dir=out,
            save_adata=save_adata,
            max_pct_mito=max_pct_mito,
        )
        return self

    def compute_umap(self, use_rep="scvi", seed=20260224, output_dir=None):
        """Compute neighbors and UMAP once.

        Call this before cluster_umap so that subsequent clustering runs
        reuse the existing UMAP coordinates instead of recomputing them.

        Parameters
        ----------
        use_rep     : str   — obsm key for the embedding (default: "scvi")
        seed        : int   — random seed for neighbors and UMAP
        output_dir  : str | None
            If provided, saves umap_base.png here.
            Falls back to {self.output_dir}/cluster if self.output_dir is set.
        """
        import matplotlib.pyplot as plt
        import scanpy as sc

        out = output_dir or (
            os.path.join(self.output_dir, "cluster") if self.output_dir else None
        )

        sc.pp.neighbors(self.adata, use_rep=use_rep, random_state=seed)
        sc.tl.umap(self.adata, random_state=seed)

        if out:
            os.makedirs(out, exist_ok=True)
            sc.pl.umap(self.adata, show=False)
            plt.savefig(
                os.path.join(out, "umap_base.png"), dpi=150, bbox_inches="tight"
            )
            plt.close()

        return self

    def cluster_umap(
        self,
        cluster_key="scvi_leiden",
        use_rep="scvi",
        resolution=None,
        seed=20260224,
        output_dir=None,
    ):
        """See utils.dm.cluster_umap for full documentation."""
        out = output_dir or (
            os.path.join(self.output_dir, "cluster") if self.output_dir else None
        )
        self.adata = _cluster_umap(
            self.adata,
            cluster_key=cluster_key,
            use_rep=use_rep,
            resolution=resolution,
            seed=seed,
            output_dir=out,
        )
        if self.clustering_tracker is None:
            self.clustering_tracker = self.adata.obs[[cluster_key]].copy()
        else:
            self.clustering_tracker[cluster_key] = self.adata.obs[cluster_key]
        return self

    def add_random_walk_group(
        self,
        obs_key="rw_0",
        n_cells=50,
        min_steps=10,
        max_steps=100,
        seed=20260322,
    ):
        """
        Generate a random walk group on the KNN graph and register it for DEG.

        Calls random_walk() to add a boolean obs column, then converts it to a
        two-category column ("rw_group" / "background") and adds it to
        self.clustering_tracker so create_prompt_df_all_clusters picks it up.

        Parameters
        ----------
        obs_key     : str   — adata.obs column name and clustering_tracker key
        n_cells     : int   — target unique cells per walk
        min_steps   : int   — minimum steps before stopping condition is checked
        max_steps   : int   — hard cap on steps
        seed        : int   — random seed
        """
        self.adata = random_walk(
            self.adata,
            n_cells=n_cells,
            min_steps=min_steps,
            max_steps=max_steps,
            obs_key=obs_key,
            seed=seed,
        )
        # convert boolean -> categorical label so rank_genes_groups can group by it
        self.adata.obs[obs_key] = (
            self.adata.obs[obs_key]
            .map({True: "rw_group", False: "background"})
            .astype("category")
        )
        if self.clustering_tracker is None:
            self.clustering_tracker = self.adata.obs[[obs_key]].copy()
        else:
            self.clustering_tracker[obs_key] = self.adata.obs[obs_key]
        return self

    def create_prompt_df(
        self,
        obs_col,
        deg_df,
        n_genes=100,
        no_think=False,
    ):
        """
        Build a prompt DataFrame for obs_col from a pre-computed DEG DataFrame.

        Pseudobulk is computed on first call for obs_col and cached in
        self.pseudobulk_tracker; not recomputed on subsequent calls.

        Parameters
        ----------
        obs_col         : str
            adata.obs column to group by.
        deg_df          : pd.DataFrame
            Pre-computed DEG DataFrame (all genes ranked, columns = group IDs).
            Typically from self.deg_tracker[obs_col] or self.deg_tracker_pc[obs_col].
        n_genes         : int | list[int]
            Number of top DEGs per group to include in prompts. If a list, one
            set of prompts is generated per k value and results are concatenated;
            a "n_genes" column is added to the output to distinguish them.
        no_think        : bool
            Whether to include <|no_think|> tags in the prompt.

        Returns
        -------
        pd.DataFrame with columns: prompt, obs_id, obs_col, n_genes[, cell_type_counts]
        """
        n_genes_list = n_genes if isinstance(n_genes, list) else [n_genes]

        if obs_col not in self.pseudobulk_tracker:
            self.create_pseudobulk(
                obs_col=obs_col,
            )

        obs_ids = [c for c in deg_df.columns if c != "background"]

        dfs = []
        for k in n_genes_list:
            deg_k = deg_df.iloc[:k]

            row = {
                "prompt": [
                    create_cell_type_prompt(
                        markers=[deg_k[obs_id].tolist()],
                        tissue=self.tissue,
                        species=self.species,
                        no_think=no_think,
                    )[0]["content"]
                    for obs_id in obs_ids
                ],
                "obs_id":  obs_ids,
                "obs_col": obs_col,
                "n_genes": k,
            }
            dfs.append(pd.DataFrame(row))
        return pd.concat(dfs, ignore_index=True)

    def create_prompt_df_all_clusters(
        self,
        deg_tracker,
        n_genes=100,
        no_think=False,
        output_dir=None,
    ):
        """
        Build prompt DataFrames for all obs_cols in deg_tracker.

        Calls create_prompt_df for each obs_col, then concatenates the results.
        Pseudobulk is computed on first call per obs_col and cached in
        self.pseudobulk_tracker (not recomputed on subsequent calls).

        Parameters
        ----------
        deg_tracker     : dict {obs_col: deg_df}
            Pre-computed DEG tracker. Pass self.deg_tracker for all genes or
            self.deg_tracker_pc for protein-coding genes only.
        n_genes         : int | list[int]
            Top-k genes per cluster. If a list, prompts are generated for each
            k and a "n_genes" column distinguishes them in the output.
        output_dir      : str | None
            If provided, saves outputs here:
              deg_tracker.pkl, pseudobulk_tracker.pkl, prompt_df.csv,
              clustering_tracker.csv, and per-k DEG CSVs in a deg/
              subdirectory named deg_{obs_col}_top{k}.csv.

        Returns
        -------
        tuple: (deg_tracker, pseudobulk_tracker, prompt_df)
            deg_tracker        : dict {obs_col: deg_df}  (the input deg_tracker)
            pseudobulk_tracker : dict {obs_col: pseudobulk_ranks}
            prompt_df          : pd.DataFrame with columns: prompt, obs_id, obs_col, n_genes
        """
        import pickle

        n_genes_list = n_genes if isinstance(n_genes, list) else [n_genes]

        dfs = [
            self.create_prompt_df(
                obs_col=obs_col,
                deg_df=deg_df,
                n_genes=n_genes_list,
                no_think=no_think,
            )
            for obs_col, deg_df in deg_tracker.items()
        ]
        prompt_df = pd.concat(dfs, ignore_index=True)

        if output_dir:
            os.makedirs(output_dir, exist_ok=True)
            with open(os.path.join(output_dir, "deg_tracker.pkl"), "wb") as f:
                pickle.dump(deg_tracker, f)
            with open(os.path.join(output_dir, "pseudobulk_tracker.pkl"), "wb") as f:
                pickle.dump(self.pseudobulk_tracker, f)
            prompt_df.to_csv(os.path.join(output_dir, "prompt_df.csv"), index=False)
            if self.clustering_tracker is not None:
                self.clustering_tracker.to_csv(
                    os.path.join(output_dir, "clustering_tracker.csv"), index=True
                )
            deg_dir = os.path.join(output_dir, "deg")
            os.makedirs(deg_dir, exist_ok=True)
            for obs_col, df in deg_tracker.items():
                col_name = obs_col.replace("/", "_")
                for k in n_genes_list:
                    df.iloc[:k].to_csv(
                        os.path.join(deg_dir, f"deg_{col_name}_top{k}.csv"), index=False
                    )

        return deg_tracker, self.pseudobulk_tracker, prompt_df
