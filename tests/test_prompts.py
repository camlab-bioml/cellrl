import os
import pickle
import subprocess
import sys
import warnings

import anndata as ad
import pandas as pd
import pytest

from cellrl import CellRL

TESTS_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_DIR = os.path.dirname(TESTS_DIR)
DATA_DIR = os.path.join(TESTS_DIR, "data")
REF_DIR = os.path.join(DATA_DIR, "reference", "prompts")


def load_pickle(path):
    with open(path, "rb") as f:
        return pickle.load(f)


def assert_tracker_equal(new, ref):
    assert new.keys() == ref.keys()
    for key in ref:
        pd.testing.assert_frame_equal(new[key], ref[key], obj=key)


def test_prompts_match_reference(tmp_path):
    # create new prompts in a temporary directory
    result = subprocess.run(
        [
            sys.executable, os.path.join(REPO_DIR, "examples", "create_training_prompts.py"),
            "--adata", os.path.join(DATA_DIR, "tiny500.h5ad"),
            "--tissue", "blood",
            "--resolutions", "1.0",
            "--seeds", "0",
            "--n_genes", "10",
            "--n_rw_groups", "1",
            "--output_dir", str(tmp_path),
        ],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr[-2000:]
    new_dir = os.path.join(tmp_path, "prompts")

    # compare prompts to reference
    for csv in ["prompt_df.csv", "clustering_tracker.csv"]:
        pd.testing.assert_frame_equal(
            pd.read_csv(os.path.join(new_dir, csv), dtype=str),
            pd.read_csv(os.path.join(REF_DIR, csv), dtype=str),
            obj=csv,
        )

    # compare degs and pseudobulk to reference
    for pkl in ["deg_tracker.pkl", "pseudobulk_tracker.pkl"]:
        assert_tracker_equal(
            load_pickle(os.path.join(new_dir, pkl)),
            load_pickle(os.path.join(REF_DIR, pkl)),
        )


# without adata.var["feature_type"] should produce warning unless silenced
def cellrl_without_feature_type():
    adata = ad.read_h5ad(os.path.join(DATA_DIR, "tiny500.h5ad"))
    # delete feature type
    del adata.var["feature_type"]
    # initialize cellrl object
    cellrl = CellRL(adata=adata, tissue="blood")
    # cluster as a user would
    cellrl.compute_umap(use_rep="scvi")
    cellrl.cluster_umap(cluster_key="leiden_r1.0_s0", use_rep="scvi", resolution=1.0, seed=0)
    return cellrl


def test_no_feature_type_warns():
    cellrl = cellrl_without_feature_type()
    # check warning occurs
    with pytest.warns(UserWarning, match="feature_type"):
        cellrl.compute_deg_trackers(min_cell_type_n=5)
    # check there's no protein-coding tracker
    assert cellrl.deg_tracker_pc == {}
    # check that the deg_tracker is still created
    assert set(cellrl.deg_tracker) == set(cellrl.clustering_tracker.columns)


def test_no_feature_type_silenced():
    cellrl = cellrl_without_feature_type()
    # run with warning silenced
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        cellrl.compute_deg_trackers(min_cell_type_n=5, silence_warning=True)
    # confirm warning was silenced
    assert not [w for w in caught if "feature_type" in str(w.message)]
    # check there's no protein-coding tracker
    assert cellrl.deg_tracker_pc == {}
