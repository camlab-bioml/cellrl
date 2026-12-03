import json
import os
import uuid

import numpy as np
import pandas as pd
import pytest

from cellrl import CellRLTrainData, CellRLRewardFun

TESTS_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_DIR = os.path.dirname(TESTS_DIR)
DATA_DIR = os.path.join(TESTS_DIR, "data")
REF_DIR = os.path.join(DATA_DIR, "reference")


@pytest.fixture(scope="module")
# load training data
def train_data():
    return CellRLTrainData(
        prompt_dir=os.path.join(REF_DIR, "prompts"),
        marker_fn=os.path.join(REPO_DIR, "examples", "resources", "cellrl_harmonized_markers_v1.csv"),
        cl_fn=os.path.join(DATA_DIR, "cl.owl.gz"),
    )


# load reward config
@pytest.fixture(scope="module")
def reward_config():
    with open(os.path.join(REF_DIR, "reward_config.json")) as f:
        return json.load(f)


@pytest.mark.parametrize("name", ["format_reward", "marker_overlap", "lineage_overlap", "total"])
def test_rewards_match_reference(train_data, reward_config, name):
    ref = pd.read_csv(os.path.join(REF_DIR, "rewards.csv"), dtype={"obs_col": str, "obs_id": str})

    # one reward at weight 1, or the full weighted config for "total"
    config = reward_config if name == "total" else {name: {**reward_config[name], "weight": 1.0}}
    reward_funs = [
        (n, args["weight"], {k: v for k, v in args.items() if k != "weight"})
        for n, args in config.items()
    ]
    scores = CellRLRewardFun(train_data, reward_funs)(
        completions=ref["completion"].tolist(),
        obs_id=ref["obs_id"].tolist(),
        obs_col=ref["obs_col"].tolist(),
    )
    np.testing.assert_allclose(scores, ref[name], rtol=0, atol=1e-9)


# a random cell type (not in CL or the marker file) gets 0 marker and lineage reward
@pytest.mark.parametrize("name", ["marker_overlap", "lineage_overlap"])
def test_unknown_cell_type(train_data, reward_config, name):
    prompts = pd.read_csv(os.path.join(REF_DIR, "prompts", "prompt_df.csv"), dtype=str)
    completion = f"Reasoning: test.\nCell type: {uuid.uuid4().hex}"
    args = {k: v for k, v in reward_config[name].items() if k != "weight"}
    scores = CellRLRewardFun(train_data, [(name, 1.0, args)])(
        completions=[completion] * len(prompts),
        obs_id=prompts["obs_id"].tolist(),
        obs_col=prompts["obs_col"].tolist(),
    )
    assert scores == [0.0] * len(prompts)
