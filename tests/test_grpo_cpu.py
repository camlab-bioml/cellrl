import os
import subprocess
import sys

import pytest

# needs the train extra; skipped in the jobs without it
pytest.importorskip("trl")

TESTS_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_DIR = os.path.dirname(TESTS_DIR)
DATA_DIR = os.path.join(TESTS_DIR, "data")


# one GRPO step of scripts/cellrl_grpo.py on CPU with a tiny model: no GPU, quantization or vLLM
def test_grpo_one_step(tmp_path):
    output_dir = tmp_path / "run"
    result = subprocess.run(
        [
            sys.executable, os.path.join(REPO_DIR, "scripts", "cellrl_grpo.py"),
            "--prompt_dir", os.path.join(DATA_DIR, "reference", "prompts"),
            "--marker_fn", os.path.join(REPO_DIR, "resources", "cellrl_harmonized_markers_v1.csv"),
            "--cl_fn", os.path.join(DATA_DIR, "cl.owl.gz"),
            "--reward_config", os.path.join(REPO_DIR, "scripts", "configs", "reward_config.json"),
            "--model_config", os.path.join(DATA_DIR, "test_model_config.json"),
            "--output", str(output_dir),
            "--max_steps", "1",
            "--per_device_train_batch_size", "2",
            "--gradient_accumulation_steps", "1",
            "--num_generations", "2",
            "--max_completion_length", "16",
            "--optim", "adamw_torch",
            "--no_quantize",
            "--vllm_mode", "none",
            "--use_cpu",
        ],
        capture_output=True,
        text=True,
        env={**os.environ, "CUDA_VISIBLE_DEVICES": ""},  # CPU only
    )
    assert result.returncode == 0, result.stderr[-3000:]
    # check the LoRA adapter was saved
    assert (output_dir / "lora_adapter" / "adapter_config.json").exists()
