import os
import subprocess
import sys

import pytest

REPO_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXAMPLES = ["preprocess_cellxgene_data.py", "create_training_prompts.py", "cellrl_grpo.py"]

# check the package can be imported
def test_import_package():
    from cellrl import CellRL, CellRLTrainData, CellRLRewardFun

# check examples scripts compiles, import and parse arguments
@pytest.mark.parametrize("script", EXAMPLES)
def test_example_help(script):
    result = subprocess.run(
        [sys.executable, os.path.join(REPO_DIR, "examples", script), "--help"],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
