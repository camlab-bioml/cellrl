[← Back to README](../README.md)

# Using the example scripts

The scripts in `examples/` wrap the package with the settings used in the paper. They are not installed with the package, so run them from the cloned repository.

## Test data from CellxGene

To try CellRL without your own data, fetch Tabula Sapiens blood from CellxGene. `examples/preprocess_cellxgene_data.py` runs QC and writes an AnnData in the [input format](../README.md#input-data) with an scVI embedding:

```bash
pip install ".[cellxgene]"

python examples/preprocess_cellxgene_data.py \
    --dataset_ids 983d5ec9-40e8-4512-9e65-a572a9c486cb \
    --output_dir data/tabula_sapiens_blood/preprocess
```

## 1. Build a prompt dataset

`examples/create_training_prompts.py` runs the prompt-building steps over a grid of resolutions, seeds and random walks:

```bash
python examples/create_training_prompts.py \
    --adata my_data.h5ad \
    --use_rep X_pca \
    --tissue blood \
    --output_dir data/my_data
```

`create_training_prompts.py` clusters the cells at 8 Leiden resolutions × 3 seeds and adds 50 random-walk groups. For each group it writes a prompt with the top 10, 25, 50 and 100 differentially expressed genes. Run `python examples/create_training_prompts.py --help` to change these settings.

## 2. Train with the CellRL reward

`examples/cellrl_grpo.py` runs the full training setup from the paper (chat template, LoRA, 4-bit quantization, vLLM):

```bash
pip install ".[train]"   # plus vllm and flash-attn for your CUDA version

python examples/cellrl_grpo.py \
    --prompt_dir data/my_data/prompts \
    --marker_fn examples/resources/cellrl_harmonized_markers_v1.csv \
    --cl_fn cl.owl \
    --reward_config examples/configs/reward_config.json \
    --output runs/my_data
```

The rewards and the model are set by two config files.

**Reward config.** `examples/configs/reward_config.json` lists the rewards and their weights. Each key is a reward, `weight` multiplies its score, and the total reward is the weighted sum. The other keys are passed to the reward (see the [reward table](../README.md#2-train-with-the-cellrl-reward)).

```json
{
    "format_reward":   {"weight": 1.0, "regex_keys": ["cell", "reasoning"]},
    "marker_overlap":  {"weight": 4.5, "beta": 2.0},
    "lineage_overlap": {"weight": 4.5, "beta": 2.0, "alpha": 2.0}
}
```

**Model config.** `examples/configs/model_config.json` sets the model for `examples/cellrl_grpo.py`:


| Key                   | Description                                                                                                                                               |
| --------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `model_name`          | Hugging Face model ID                                                                                                                                     |
| `model_init_kwargs`   | passed to`from_pretrained` when loading the model (e.g. `attn_implementation`, `dtype`). 4-bit quantization is added by the script unless `--no_quantize` |
| `generation_kwargs`   | extra sampling settings for generation during training (e.g. stop tokens), passed to vLLM or Hugging Face`generate`; `null` for none                      |
| `lora_target_modules` | model layers the LoRA adapter is applied to                                                                                                               |

## 3. Inference

Serve the base model with the trained LoRA adapter using vLLM:

```bash
vllm serve Qwen/Qwen3-4B-Instruct-2507 \
    --enable-lora \
    --lora-modules cellrl=runs/my_data/lora_adapter \
    --max-lora-rank 16
```

Query the model on new prompts:

```bash
python examples/create_training_prompts.py \
    --adata my_data.h5ad \
    --use_rep X_pca \
    --tissue blood \
    --resolutions 1.75 \
    --seeds 2026 \
    --n_genes 50 \
    --n_rw_groups 0 \
    --output_dir data/my_data_heldout
```

Then extract the predicted cell type with the same function the reward uses:

```python
import pandas as pd
from openai import OpenAI
from cellrl.dm.get_cl_id import extract_cell_type

client = OpenAI(base_url="http://localhost:8000/v1", api_key="EMPTY")
prompts = pd.read_csv("data/my_data_heldout/prompts/prompt_df.csv")

response = client.chat.completions.create(
    model="cellrl",  # adapter name from --lora-modules
    messages=[{"role": "user", "content": prompts["prompt"][0]}],
)
answer = response.choices[0].message.content
print(extract_cell_type(answer))  # text after "Cell type:"
```
