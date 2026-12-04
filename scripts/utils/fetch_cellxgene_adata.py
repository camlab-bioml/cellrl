import cellxgene_census
import numpy as np


def fetch_cellxgene_adata(
    census_version="2025-11-08",
    collection_ids=None,
    dataset_ids=None,
    n_cells=None,
    seed=0,
):
    """Stream AnnData from CellxGene Census, with gene symbols as var_names.

    Pass either collection_ids (resolved to dataset_ids via census metadata)
    or dataset_ids (queried directly).

    Parameters
    ----------
    census_version  : str
    collection_ids  : list[str] | None
    dataset_ids     : list[str] | None
    n_cells         : int | None
        If set, fetch a random subset of this many cells (None = all cells).
    seed            : int
        Random seed for the subset.

    Returns
    -------
    AnnData with raw counts in X, layers["normalized"] and obsm["scvi"].
    """
    print(f"[fetch] Opening census {census_version} ...")
    with cellxgene_census.open_soma(census_version=census_version) as census:
        human = census["census_data"]["homo_sapiens"]

        if collection_ids is not None:
            # get cellxgene metadata
            datasets_df = census["census_info"]["datasets"].read(
                column_names=["collection_id", "collection_name", "dataset_id", "dataset_title"]
            ).concat().to_pandas()

            # filter to just the requested collections
            filtered_df = datasets_df[datasets_df["collection_id"].isin(collection_ids)]
            if filtered_df.empty:
                raise ValueError(f"No datasets found for collection_id(s) {collection_ids}")
            print(f"[fetch] Matched collections:\n{filtered_df[['collection_name', 'dataset_title']].to_string()}\n")

            # resolve to dataset_ids
            dataset_ids = filtered_df["dataset_id"].unique().tolist()
            print(f"[fetch] Found {len(dataset_ids)} dataset(s) across {len(collection_ids)} collection(s)")

        value_query = f"dataset_id in {dataset_ids}"

        # optional random subset of cells
        if n_cells is None:
            cell_query = {"obs_value_filter": value_query}
        else:
            cell_ids = human.obs.read(
                value_filter=value_query, column_names=["soma_joinid"]
            ).concat().to_pandas()["soma_joinid"]
            rng = np.random.default_rng(seed)
            cell_query = {"obs_coords": np.sort(rng.choice(cell_ids, n_cells, replace=False))}
            print(f"[fetch] Sampling {n_cells:,} of {len(cell_ids):,} cells")

        adata = cellxgene_census.get_anndata(
            census,
            organism="homo_sapiens",
            measurement_name="RNA",
            obs_embeddings=["scvi"],
            X_name="raw",
            X_layers=["normalized"],
            **cell_query,               # optional random subset
        )
    print(f"[fetch] {adata.n_obs:,} cells × {adata.n_vars:,} genes")

    # use gene symbols as var_names (required for readable DEG output)
    adata.var_names = adata.var["feature_name"]
    adata.var_names_make_unique()
    adata.var.index.name = None

    return adata
