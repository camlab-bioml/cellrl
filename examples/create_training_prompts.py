#!/usr/bin/env python
"""
Run the CellRL clustering/DEG pipeline on an AnnData and write training prompts.

Clustering is performed at each (resolution × seed) combination, producing
one DEG set per run. Optional random walk groups add further DEG sets.
All prompts are concatenated and saved under output_dir.

Input AnnData requirements
--------------------------
- var_names                 : gene symbols (matched against the marker file's gene_name)
- adata.X                   : counts; averaged per group for the pseudobulk used by the rewards
- adata.layers["normalized"]: normalized expression; used for Wilcoxon DEGs
- adata.obsm[<use_rep>]     : embedding for neighbors/clustering (e.g. "scvi", "X_pca")
- adata.var["feature_type"] : gene type; recommended. If present, prompts use protein-coding
                              genes only; if absent, prompts use all genes (with a warning)

preprocess_cellxgene_data.py produces an AnnData that meets these requirements.

Example (Tabula Sapiens blood)
-------
python examples/create_training_prompts.py \\
    --adata data/tabula_sapiens_blood/preprocess/preprocessed.h5ad \\
    --tissue blood \\
    --output_dir data/tabula_sapiens_blood
"""

import argparse
import os
import anndata as ad
from cellrl.cellrl.cellrl import CellRL


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_params():
    p = argparse.ArgumentParser(
        description="Run CellRL clustering/DEG pipeline on an AnnData and write training prompts",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    # --- data ---
    p.add_argument(
        "--adata",
        required=True,
        help="Path to input .h5ad (see requirements in the script docstring)",
    )
    p.add_argument(
        "--use_rep",
        default="scvi",
        help="adata.obsm key of the embedding used for neighbors, UMAP and clustering (e.g. scvi, X_pca)",
    )
    p.add_argument(
        "--tissue",
        default="multi-tissue",
        help="Tissue label used in CellRL prompts",
    )

    # --- output ---
    p.add_argument(
        "--output_dir",
        required=True,
        help="Base output directory; cluster/ and prompts/ written here",
    )

    # --- clustering ---
    p.add_argument(
        "--resolutions",
        nargs="+",
        type=float,
        default=[0.3, 0.6, 1.0, 1.25, 1.5, 2.0, 3.0, 5.0],
        metavar="RES",
        help="Leiden clustering resolutions",
    )
    p.add_argument(
        "--seeds",
        nargs="+",
        type=int,
        default=[0, 1, 2],
        metavar="SEED",
        help="Random seeds (one run per resolution × seed pair)",
    )

    # --- DEG / prompts ---
    p.add_argument(
        "--min_cell_type_n",
        type=int,
        default=5,
        help="Min cells per cluster to include in DEG / prompts",
    )
    p.add_argument(
        "--n_genes",
        nargs="+",
        type=int,
        default=[10, 25, 50, 100],
        help="Top-k DEGs per cluster; pass multiple values to generate prompts for each (e.g. --n_genes 10 25 50 100)",
    )
    p.add_argument(
        "--silence_warning",
        action="store_true",
        default=False,
        help="Don't warn when adata.var['feature_type'] is missing",
    )

    # --- random walk groups ---
    p.add_argument(
        "--n_rw_groups",
        type=int,
        default=50,
        help="Number of random walk groups to generate (0 = disabled)",
    )
    p.add_argument(
        "--rw_n_cells",
        type=int,
        default=50,
        help="Target unique cells to collect per random walk",
    )
    p.add_argument(
        "--rw_min_steps",
        type=int,
        default=10,
        help="Minimum walk steps before stopping condition is checked",
    )
    p.add_argument(
        "--rw_max_steps",
        type=int,
        default=100,
        help="Hard cap on random walk steps",
    )

    # --- output options ---
    p.add_argument(
        "--save_adata",
        action="store_true",
        default=False,
        help="Save clustered adata to {output_dir}/cluster/adata.h5ad",
    )

    return p.parse_args()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    params = parse_params()

    n_runs = len(params.resolutions) * len(params.seeds)
    print(f"Input       : {params.adata}")
    print(f"Clustering  : {len(params.resolutions)} resolutions × {len(params.seeds)} seeds = {n_runs} runs")
    print(f"Output      : {params.output_dir}")
    print()

    # 1. Load + check requirements --------------------------------------------
    adata = ad.read_h5ad(params.adata)
    print(f"[load] {adata.n_obs:,} cells × {adata.n_vars:,} genes")
    if "normalized" not in adata.layers:
        raise ValueError("adata.layers['normalized'] not found; required for DEGs.")
    if params.use_rep not in adata.obsm:
        raise ValueError(
            f"adata.obsm['{params.use_rep}'] not found; set --use_rep to one of {list(adata.obsm.keys())}."
        )

    # 2. Init CellRL ----------------------------------------------------------
    cellrl = CellRL(
        adata=adata,
        tissue=params.tissue,
        species="human",
        verbose=True,
        output_dir=params.output_dir,
    )

    # 3. UMAP (once) ----------------------------------------------------------
    print("\n[umap] Computing UMAP ...")
    cellrl.compute_umap(use_rep=params.use_rep)

    # 4. Cluster: resolution × seed ------------------------------------------
    # cluster_umap reuses the existing X_umap for plotting instead of recomputing
    print(f"\n[cluster] Running {n_runs} clustering runs ...")
    for res in params.resolutions:
        for seed in params.seeds:
            cluster_key = f"leiden_r{res}_s{seed}"
            print(f"  resolution={res}  seed={seed}  ->  {cluster_key}")
            cellrl.cluster_umap(
                cluster_key=cluster_key,
                use_rep=params.use_rep,
                resolution=res,
                seed=seed,
            )

    # 5. Random walk groups (optional) ----------------------------------------
    if params.n_rw_groups > 0:
        print(f"\n[rw_groups] Generating {params.n_rw_groups} random walk groups ...")
        for i in range(params.n_rw_groups):
            rw_key = f"rw_{i}"
            print(f"  walk {i}  ->  {rw_key}")
            cellrl.add_random_walk_group(
                obs_key=rw_key,
                n_cells=params.rw_n_cells,
                min_steps=params.rw_min_steps,
                max_steps=params.rw_max_steps,
                seed=i,
            )

    # 6. Export clustering tracker ---------------------------------------------
    
    cluster_dir = os.path.join(params.output_dir, "cluster")
    os.makedirs(cluster_dir, exist_ok=True)
    if cellrl.clustering_tracker is not None:
        cellrl.clustering_tracker.to_csv(
            os.path.join(cluster_dir, "clustering_tracker.csv"), index=True
        )
        print(f"\n[save] clustering_tracker.csv written ({cellrl.clustering_tracker.shape[1]} columns)")
    
    # 6. Export final data -----------------------------------------------------
    if params.save_adata:
        print(f"[save] Writing final adata to {cluster_dir}/adata.h5ad ...")
        cellrl.adata.write_h5ad(os.path.join(cluster_dir, "adata.h5ad"))

    # 7. DEG  ------------------------------------------------------------------
    print(f"\n[deg] Computing DEGs for all {n_runs} cluster sets ...")
    cellrl.compute_deg_trackers(
        min_cell_type_n=params.min_cell_type_n,
        silence_warning=params.silence_warning,
    )

    # 8. Generate prompts
    # build prompts from protein-coding genes if adata.var['feature_type'] exists
    if cellrl.deg_tracker_pc:
        print(f"\n[prompts] Building prompts (protein-coding genes)...")
        deg_tracker = cellrl.deg_tracker_pc
    else:
        # otherwise use all genes (compute_deg_trackers will throw a warning by default)
        print(f"\n[prompts] Building prompts (all genes)...")
        deg_tracker = cellrl.deg_tracker
        
    cellrl.create_prompt_df_all_clusters(
        deg_tracker=deg_tracker,
        n_genes=params.n_genes,
        output_dir=os.path.join(params.output_dir, "prompts"),
    )

    print(f"\n[done] -> {params.output_dir}")


if __name__ == "__main__":
    main()
