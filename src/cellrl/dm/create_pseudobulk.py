import scanpy as sc
import pandas as pd


def create_pseudobulk(
    adata,
    groupby,
    layer=None,
):
    """
    Compute per-group pseudobulk means and ranks.

    Parameters
    ----------
    adata   : AnnData
    groupby : str
        adata.obs column to group by.
    layer   : str | None
        adata.layers key to aggregate. 
    """
    agg_layer = layer

    pb_adata = sc.get.aggregate(
        adata,
        by=groupby,
        func='mean',
        layer=agg_layer)

    pseudobulk_df = pd.DataFrame(
        pb_adata.layers["mean"],
        columns = pb_adata.var_names,
        index = pb_adata.obs[groupby]
    )

    pseudobulk_ranks = pseudobulk_df.rank(ascending=True)

    return{
        "counts": pseudobulk_df,
        "ranks": pseudobulk_ranks
    }
