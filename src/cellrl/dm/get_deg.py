import pandas as pd
import scanpy as sc


def get_deg(adata, obs_col, min_cell_type_n=5):
    """
    Compute differential expression genes (DEGs) per group in obs_col.

    Cells belonging to groups with fewer than min_cell_type_n cells are
    excluded before ranking. Uses Wilcoxon rank-sum on the "normalized" layer.
    All genes are ranked; callers are responsible for slicing to the desired k.

    Parameters
    ----------
    adata          : AnnData
    obs_col        : str
        adata.obs column to group by (e.g. "scvi_leiden",
        "cell_type_ontology_term_id").
    min_cell_type_n : int
        Minimum number of cells required for a group to be included.

    Returns
    -------
    pd.DataFrame
        Columns are group IDs (obs_col values), rows are ranked gene names
        (all genes, highest-ranked first).
    """
    # identify groups below the minimum cell count threshold
    counts = adata.obs[obs_col].value_counts()
    rm_groups = list(counts[counts < min_cell_type_n].index)

    if rm_groups:
        print(
            f"Removing {len(rm_groups)} group(s) from '{obs_col}' with fewer than "
            f"{min_cell_type_n} cells: {rm_groups}"
        )

    adata = adata[~adata.obs[obs_col].isin(rm_groups)].copy()

    sc.tl.rank_genes_groups(
        adata,
        groupby=obs_col,
        layer="normalized",
        n_genes=adata.n_vars,
        method="wilcoxon",
    )

    # get DEG names and scores
    names = pd.DataFrame(adata.uns["rank_genes_groups"]["names"])
    scores = pd.DataFrame(adata.uns["rank_genes_groups"]["scores"])
    
    # sort each group's genes by score, then by gene name to break ties
    # scanpy leaves tied genes in arbitrary order that can differ between machines
    ranked = {}
    for group in names.columns:
        df = pd.DataFrame({"name": names[group], "score": scores[group]})
        df = df.sort_values(["score", "name"], ascending=[False, True])
        # keep only names; to_numpy drops the index so pandas doesn't undo the sort
        ranked[group] = df["name"].to_numpy()

    return pd.DataFrame(ranked)
