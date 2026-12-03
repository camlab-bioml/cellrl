import os
import matplotlib.pyplot as plt
import scanpy as sc


def cluster_umap(
    adata,
    cluster_key="scvi_leiden",
    use_rep="scvi",
    resolution=None,
    seed=20260224,
    output_dir=None,
):
    """
    Leiden clustering + optional UMAP on an AnnData using a precomputed embedding.

    Parameters
    ----------
    adata       : AnnData
    cluster_key : str
        obs column name for cluster labels.
    use_rep     : str
        obsm key for the embedding used to build the neighbor graph.
    resolution  : float | None
        Leiden resolution. If None, uses scanpy's default (1.0).
    seed        : int
        Random seed for neighbors, Leiden, and UMAP.
    output_dir  : str | None
        If provided, compute UMAP and save umap_{cluster_key}.png here.

    Returns
    -------
    adata : AnnData  (with cluster_key column added/updated)
    """
    sc.pp.neighbors(adata, use_rep=use_rep, random_state=seed)

    leiden_kwargs = dict(key_added=cluster_key, random_state=seed)
    if resolution is not None:
        leiden_kwargs["resolution"] = resolution
    sc.tl.leiden(adata, **leiden_kwargs)

    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
        if "X_umap" not in adata.obsm:
            sc.tl.umap(adata, random_state=seed)
        sc.pl.umap(adata, color=cluster_key, show=False)
        plt.savefig(
            os.path.join(output_dir, f"umap_{cluster_key}.png"),
            dpi=150, bbox_inches="tight",
        )
        plt.close()

    return adata
