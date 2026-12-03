#!/usr/bin/env python
"""
Fetch data from CellXGene and preprocess it (QC + doublet removal).

Writes {output_dir}/preprocessed.h5ad, the input for create_training_prompts.py,
plus QC plots and a preprocessing log.

Example (Tabula Sapiens blood)
-------
python examples/preprocess_cellxgene_data.py \\
    --dataset_ids 983d5ec9-40e8-4512-9e65-a572a9c486cb \\
    --output_dir data/tabula_sapiens_blood/preprocess
"""

import argparse
import cellxgene_census
from cellrl.dm.preprocess_cellxgene import preprocess_cellxgene


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_params():
    p = argparse.ArgumentParser(
        description="Fetch CellXGene data and preprocess it (QC + doublet removal)",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    # --- data (mutually exclusive: collection_ids or dataset_ids) ---
    data_group = p.add_mutually_exclusive_group(required=True)
    data_group.add_argument(
        "--collection_ids",
        nargs="+",
        default=None,
        metavar="ID",
        help="One or more CellXGene collection_ids; all datasets within are fetched",
    )
    data_group.add_argument(
        "--dataset_ids",
        nargs="+",
        default=None,
        metavar="ID",
        help="One or more CellXGene dataset_ids; fetched directly",
    )
    p.add_argument(
        "--census_version",
        default="2025-11-08",
        help="CellXGene census version",
    )

    # --- output ---
    p.add_argument(
        "--output_dir",
        required=True,
        help="Output directory; preprocessed.h5ad, QC plots and preprocessing_log.txt written here",
    )

    # --- QC ---
    p.add_argument(
        "--max_pct_mito",
        type=float,
        default=100.0,
        help="Max mitochondrial %% cutoff for QC (100 = no filter)",
    )

    return p.parse_args()


# ---------------------------------------------------------------------------
# Data fetching
# ---------------------------------------------------------------------------

def fetch_adata(census_version: str, collection_ids: list = None, dataset_ids: list = None):
    """Stream AnnData from CellXGene census.

    Pass either collection_ids (resolved to dataset_ids via census metadata)
    or dataset_ids (queried directly).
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

        adata = cellxgene_census.get_anndata(
            census,
            organism="homo_sapiens",
            measurement_name="RNA",
            obs_value_filter=value_query,
            obs_embeddings=["scvi"],
            X_name="raw",           # ln(read / lib_size × 10 000 + 1)
            X_layers=["normalized"],
        )
    print(f"[fetch] {adata.n_obs:,} cells × {adata.n_vars:,} genes")
    return adata


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    params = parse_params()

    if params.collection_ids:
        print(f"Collections : {params.collection_ids}")
    else:
        print(f"Datasets    : {params.dataset_ids}")
    print(f"Census      : {params.census_version}")
    print(f"Output      : {params.output_dir}")
    print()

    # 1. Fetch ----------------------------------------------------------------
    adata = fetch_adata(
        params.census_version,
        collection_ids=params.collection_ids,
        dataset_ids=params.dataset_ids,
    )

    # Use gene symbols as var_names (required for readable DEG output)
    adata.var_names = adata.var["feature_name"]
    adata.var_names_make_unique()
    adata.var.index.name = None

    # 2. Preprocess + save ----------------------------------------------------
    print("[preprocess] Running QC and doublet detection ...")
    preprocess_cellxgene(
        adata,
        verbose=True,
        output_dir=params.output_dir,
        save_adata=True,
        max_pct_mito=params.max_pct_mito,
    )

    print(f"\n[done] -> {params.output_dir}/preprocessed.h5ad")


if __name__ == "__main__":
    main()
