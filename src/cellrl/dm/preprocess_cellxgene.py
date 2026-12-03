import os
import matplotlib.pyplot as plt
import scanpy as sc


def preprocess_cellxgene(
    adata,
    verbose=False,
    output_dir=None,
    save_adata=False,
    max_pct_mito=100,
):
    """
    Preprocess a cellxgene AnnData: QC metrics and doublet detection/removal.

    Assumes the object came from cellxgene census and therefore has:
      - adata.var["feature_name"] (gene symbols)
      - adata.obs["donor_id"]     (batch key for scrublet)
      - adata.obs["cell_type"]    (cell type labels)

    Parameters
    ----------
    adata        : AnnData
    verbose      : bool
    output_dir   : str | None
        If provided, write QC plots and a preprocessing log here.
        Exports: qc_violin.png, qc_scatter.png, doublets_detected.png,
                 available_cell_types.png, available_cell_types.csv,
                 preprocessing_log.txt.
    save_adata   : bool
        If True and output_dir is set, save preprocessed adata to
        {output_dir}/preprocessed.h5ad.
    max_pct_mito : float
        Maximum mitochondrial read percentage. Cells above this threshold are
        removed. Default 100 (no cells removed).

    Returns
    -------
    adata : AnnData  (doublets removed, high-mito cells filtered)
    """
    log_lines = []

    def log(msg):
        log_lines.append(msg)
        if verbose:
            print(msg)

    if output_dir:
        os.makedirs(output_dir, exist_ok=True)

    # ------------------------------------------------------------------
    # 1. QC gene annotation
    # ------------------------------------------------------------------
    gene_names = adata.var["feature_name"]

    adata.var["mt"] = gene_names.str.startswith("MT-").values
    adata.var["ribo"] = gene_names.str.startswith(("RPS", "RPL")).values
    adata.var["hb"] = gene_names.str.contains(r"^HB[^(P)]").values

    sc.pp.calculate_qc_metrics(
        adata, qc_vars=["mt", "ribo", "hb"], inplace=True, log1p=False
    )
    log(f"QC metrics calculated for {adata.n_obs} cells.")

    # ------------------------------------------------------------------
    # 2. Mitochondrial filter
    # ------------------------------------------------------------------
    n_before_mito = adata.n_obs
    adata = adata[adata.obs["pct_counts_mt"] <= max_pct_mito].copy()
    n_removed_mito = n_before_mito - adata.n_obs
    log(f"Mitochondrial filter (max {max_pct_mito}%): removed {n_removed_mito} cells, {adata.n_obs} remain.")

    # ------------------------------------------------------------------
    # 3. QC plots
    # ------------------------------------------------------------------
    if output_dir:
        sc.pl.violin(
            adata,
            ["n_genes_by_counts", "total_counts", "pct_counts_mt"],
            jitter=0.4,
            multi_panel=True,
            show=False,
        )
        plt.savefig(
            os.path.join(output_dir, "qc_violin.png"), dpi=150, bbox_inches="tight"
        )
        plt.close()

        sc.pl.scatter(
            adata, "total_counts", "n_genes_by_counts",
            color="pct_counts_mt", show=False,
        )
        plt.savefig(
            os.path.join(output_dir, "qc_scatter.png"), dpi=150, bbox_inches="tight"
        )
        plt.close()

    # ------------------------------------------------------------------
    # 4. Doublet detection
    # ------------------------------------------------------------------
    sc.pp.scrublet(adata, batch_key="donor_id")

    n_total = adata.n_obs
    n_doublets = int(adata.obs["predicted_doublet"].sum())
    log(f"Doublets detected: {n_doublets}/{n_total} cells.")

    if output_dir:
        fig, ax = plt.subplots(figsize=(6, 4))
        adata.obs["doublet_score"].hist(bins=50, ax=ax)
        ax.axvline(0.5, color="red", linestyle="--", label="threshold (0.5)")
        ax.set_xlabel("Doublet score")
        ax.set_ylabel("Count")
        ax.set_title(f"Doublet scores — {n_doublets}/{n_total} predicted doublets")
        ax.legend()
        fig.tight_layout()
        fig.savefig(
            os.path.join(output_dir, "doublets_detected.png"),
            dpi=150, bbox_inches="tight",
        )
        plt.close(fig)

    # ------------------------------------------------------------------
    # 5. Remove doublets
    # ------------------------------------------------------------------
    adata = adata[~adata.obs["predicted_doublet"]].copy()
    n_remaining = adata.n_obs
    log(f"Doublets removed: {n_remaining}/{n_total} cells remain.")

    # ------------------------------------------------------------------
    # 6. Available cell types
    # ------------------------------------------------------------------
    ct_counts = adata.obs["cell_type"].value_counts()
    log(f"Available cell types ({len(ct_counts)}):")
    for ct, n in ct_counts.items():
        log(f"  {ct}: {n}")

    if output_dir:
        fig, ax = plt.subplots(figsize=(10, max(4, len(ct_counts) * 0.35)))
        ct_counts.plot(kind="barh", ax=ax)
        ax.set_xlabel("Number of cells")
        ax.set_title("Available cell types")
        fig.tight_layout()
        fig.savefig(
            os.path.join(output_dir, "available_cell_types.png"),
            dpi=150, bbox_inches="tight",
        )
        plt.close(fig)

        ct_counts.to_csv(
            os.path.join(output_dir, "available_cell_types.csv"),
            header=["n_cells"],
        )

    # ------------------------------------------------------------------
    # 7. Write log
    # ------------------------------------------------------------------
    if output_dir:
        with open(os.path.join(output_dir, "preprocessing_log.txt"), "w") as f:
            f.write("\n".join(log_lines) + "\n")

    # ------------------------------------------------------------------
    # 8. Save adata
    # ------------------------------------------------------------------
    if save_adata and output_dir:
        save_path = os.path.join(output_dir, "preprocessed.h5ad")
        adata.write_h5ad(save_path)
        log(f"Saved preprocessed adata to {save_path}.")

    return adata
