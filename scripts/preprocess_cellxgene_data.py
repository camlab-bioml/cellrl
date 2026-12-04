#!/usr/bin/env python
"""
Fetch data from CellXGene and preprocess it (QC + doublet removal).

Writes {output_dir}/preprocessed.h5ad, the input for create_training_prompts.py,
plus QC plots and a preprocessing log.

Example (Tabula Sapiens blood)
-------
python scripts/preprocess_cellxgene_data.py \\
    --dataset_ids 983d5ec9-40e8-4512-9e65-a572a9c486cb \\
    --output_dir data/tabula_sapiens_blood/preprocess
"""

import argparse
from cellrl.dm.preprocess_cellxgene import preprocess_cellxgene
from utils.fetch_cellxgene_adata import fetch_cellxgene_adata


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
    adata = fetch_cellxgene_adata(
        params.census_version,
        collection_ids=params.collection_ids,
        dataset_ids=params.dataset_ids,
    )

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
