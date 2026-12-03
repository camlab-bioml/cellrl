import json
import os

from cellrl import CellRLRewardFun

REF_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "reference")

# check the test reference reward config
def test_reward_config():
    with open(os.path.join(REF_DIR, "reward_config.json")) as f:
        config = json.load(f)
    # check for method name and weight
    for name, args in config.items():
        assert hasattr(CellRLRewardFun, f"_{name}"), f"no reward method _{name}"
        assert "weight" in args, f"{name} has no weight"
