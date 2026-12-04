# CellRL

[![tests](https://img.shields.io/github/actions/workflow/status/camlab-bioml/cellrl/tests.yml?branch=main&label=tests)](https://github.com/camlab-bioml/cellrl/actions/workflows/tests.yml)
[![python](https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12-blue)](pyproject.toml)
[![license](https://img.shields.io/badge/license-MIT-green)](LICENSE)
[![container](https://img.shields.io/badge/container-ghcr.io-blue?logo=docker)](https://github.com/camlab-bioml/cellrl-containers)
[![colab](https://img.shields.io/badge/demo-Colab-F9AB00?logo=googlecolab)](https://colab.research.google.com/github/camlab-bioml/cellrl/blob/main/notebooks/quickstart.ipynb)

CellRL is a reinforcement learning framework to post-train open-weight LLMs for cell type annotation, without requiring ground-truth labels. It uses reinforcement learning with verifiable rewards (RLVR) based on biologically-grounded rewards that utilize marker gene databases and the Cell Ontology. You can train a model directly on the unlabelled dataset you want to annotate, on a single GPU, and keep your data on your own hardware.

![CellRL overview](docs/fig1a.png)

**[Try CellRL in Colab](#try-cellrl-in-colab)** · **[Installation](#installation)** · **[Using the package](#using-the-package)** · **[Example scripts](docs/example_scripts.md)** · **[Marker reference](#marker-reference)** · **[Reproducibility](#reproducibility)**

## Try CellRL in Colab

Code demo is available at [notebooks/quickstart.ipynb](notebooks/quickstart.ipynb) ([open in Colab](https://colab.research.google.com/github/camlab-bioml/cellrl/blob/main/notebooks/quickstart.ipynb)).

## Installation

### Containers

The CellRL container has the package (without the example scripts or marker reference) installed with recommended software dependency versions.

```bash
# Docker
docker pull ghcr.io/camlab-bioml/cellrl:v0.1.0

# Apptainer / Singularity
apptainer pull oras://ghcr.io/camlab-bioml/cellrl-sif:v0.1.0
```

### pip

To install only the package (without the example scripts or marker reference):

```bash
pip install git+https://github.com/camlab-bioml/cellrl.git
```

**(Recommended)** The example scripts and marker reference are not part of the main package, so if you would like to use them, clone the repository:

```bash
git clone https://github.com/camlab-bioml/cellrl.git
cd cellrl
pip install .
```

### Optional dependencies


| Extra       | Installs                                               | Needed for                                          |
| ----------- | ------------------------------------------------------ | --------------------------------------------------- |
| `cellxgene` | `cellxgene-census`                                     | `scripts/preprocess_cellxgene_data.py`              |
| `train`     | `torch`, `transformers`, `trl`, `peft`, `bitsandbytes` | GRPO training (package or `scripts/cellrl_grpo.py`) |

From the cloned repository:

```bash
pip install ".[cellxgene]"
pip install ".[cellxgene,train]"
```

For GPU training, see [GPU training packages](#gpu-training-packages).

## Using the package

### Input data

Prompts are built from an AnnData (`.h5ad`) with:


| Field                        | Contents                                                                                                                 |
| ---------------------------- | ------------------------------------------------------------------------------------------------------------------------ |
| `adata.var_names`            | gene symbols (matched to the marker genes)                                                                               |
| `adata.X`                    | raw counts (used for the pseudobulk in the rewards)                                                                      |
| `adata.layers["normalized"]` | library-size normalized expression (used for DEGs)                                                                       |
| `adata.obsm[<use_rep>]`      | a cell embedding for clustering, e.g.`X_pca` or `X_scVI`                                                                 |
| `adata.var["feature_type"]`  | recommended: gene biotype (e.g.`protein_coding`). If present, prompts use protein-coding genes only; otherwise all genes |

### 1. Build a prompt dataset

```python
import anndata as ad
from cellrl import CellRL

adata = ad.read_h5ad("my_data.h5ad")
cellrl = CellRL(adata=adata, tissue="blood")

# cluster cells (each cluster seed and resolution becomes one set of prompts)
cellrl.compute_umap(use_rep="X_pca")
for seed in [0, 1]:
    cellrl.cluster_umap(cluster_key=f"leiden_r1.0_s{seed}", use_rep="X_pca", resolution=1.0, seed=seed)

# optional: a random walk group on the neighbor graph
cellrl.add_random_walk_group(obs_key="rw_0", seed=0)

# DEGs per cluster, then one prompt per cluster and n_genes
cellrl.compute_deg_trackers(min_cell_type_n=5)
cellrl.create_prompt_df_all_clusters(
    deg_tracker=cellrl.deg_tracker_pc or cellrl.deg_tracker,  # protein-coding if available
    n_genes=[10, 25, 50, 100],
    output_dir="data/my_data/prompts",
)
```

Prompts are written to `data/my_data/prompts/`:


| File                     | Contents                                                    |
| ------------------------ | ----------------------------------------------------------- |
| `prompt_df.csv`          | one row per prompt:`prompt`, `obs_id`, `obs_col`, `n_genes` |
| `deg_tracker.pkl`        | ranked DEGs per grouping                                    |
| `pseudobulk_tracker.pkl` | pseudobulk gene ranks per grouping, used by the rewards     |
| `deg/`                   | top-k DEG lists as CSV                                      |

Example prompt:

```
Given the following 10 marker genes upregulated in a group of cells from a single-cell transcriptomics experiment in human blood tissue, identify the most likely cell type.

Genes: VCAN, CST3, LYZ, PSAP, S100A10, ANXA2, CTSS, FCN1, NPC2, LGALS1

Rules:
- Do not include alternatives
- Be concise. You must keep your reasoning below 5 sentences.
- When possible, select the most specific applicable Cell Ontology term.
- Return only cell types found in the Cell Ontology (CL) database

Respond in exactly this format:
Reasoning: <your reasoning>
Cell type: <cell ontology name>
```

### 2. Train with the CellRL reward

`CellRLRewardFun` is a reward function for [TRL](https://huggingface.co/docs/trl)'s `GRPOTrainer`. Pass it as `reward_funcs` and train on the prompt dataset.

The reward needs the Cell Ontology. Download the latest release:

```bash
wget http://purl.obolibrary.org/obo/cl.owl
```

```python
from cellrl import CellRLTrainData, CellRLRewardFun
from trl import GRPOConfig, GRPOTrainer

train_data = CellRLTrainData(
    prompt_dir="data/my_data/prompts",
    marker_fn="resources/cellrl_harmonized_markers_v1.csv",
    cl_fn="cl.owl",
)

# (name, weight, kwargs) for each reward; the total is the weighted sum
reward_fun = CellRLRewardFun(
    train_data=train_data,
    reward_funs=[
        ("format_reward", 1.0, {"regex_keys": ["cell", "reasoning"]}),
        ("marker_overlap", 4.5, {"beta": 2.0}),
        ("lineage_overlap", 4.5, {"beta": 2.0, "alpha": 2.0}),
    ],
)

trainer = GRPOTrainer(
    model="Qwen/Qwen3-4B-Instruct-2507",
    reward_funcs=reward_fun,
    train_dataset=train_data.prompt_dataset,
    args=GRPOConfig(output_dir="runs/my_run", remove_unused_columns=False),  # keep columns (obs_id/obs_col) for the reward
)
trainer.train()
```


| Reward            | Score                                                                                                                                                                                                                      | Parameters                                                                                                                   |
| ----------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------- |
| `format_reward`   | fraction of the required fields present in the answer (0, 0.5 or 1)                                                                                                                                                        | `regex_keys`: fields to require; `"cell"` = `Cell type:`, `"reasoning"` = `Reasoning:`                                       |
| `marker_overlap`  | average pseudobulk rank of the predicted cell type's marker genes in this group, min-max scaled across all groups of the same clustering (1 = the group where the markers rank highest)                                    | `beta`: exponent on the scaled score; higher values penalize partial matches more                                            |
| `lineage_overlap` | the`marker_overlap` score of the predicted cell type relative to the other cell types in its Cell Ontology lineage (sub- and superclasses), highest when the predicted term fits better than its ancestors and descendents | `beta`: as in `marker_overlap`; `alpha`: exponent on the lineage-relative score. Higher values penalize partial matches more |

For the GPU memory needed to train a given model, see [Memory requirements for LLM training and inference](https://medium.com/@manuelescobar-dev/memory-requirements-for-llm-training-and-inference-97e4ab08091b).

### 3. Inference

Serve the trained model with your inference engine of choice (e.g. vLLM), and extract the predicted cell type from each answer with the same function the reward uses:

```python
from cellrl.dm.get_cl_id import extract_cell_type

extract_cell_type("Reasoning: VCAN, LYZ and FCN1 mark monocytes.\nCell type: classical monocyte")
# 'classical monocyte'
```

## Using the example scripts

The scripts in `scripts/` wrap the package with the settings used in the paper: see [Using the example scripts](docs/example_scripts.md).

## Marker reference

The marker and lineage rewards score a predicted cell type by how highly its marker genes rank in the cluster's pseudobulk. Markers come from `resources/cellrl_harmonized_markers_v1.csv` covering human Cell Ontology cell types from CellMarker 2.0, CellTypist and the HuBMAP ASCT+B tables.

The reward only uses two columns:


| Column      | Description                                     |
| ----------- | ----------------------------------------------- |
| `cell_id`   | Cell Ontology ID (e.g.`CL:0000236`)             |
| `gene_name` | marker gene symbol; matched to`adata.var_names` |

A minimal marker file is one row per (cell type, marker gene):

```
cell_id,gene_name
CL:0000236,MS4A1
CL:0000236,CD79A
CL:0000084,CD3E
```

To add or change markers, edit a copy of the CSV and pass it with `--marker_fn` (or `marker_fn=` in `CellRLTrainData`):


| To                           | Do                                                                         |
| ---------------------------- | -------------------------------------------------------------------------- |
| Add a marker gene            | add a row with the cell type's`cell_id` and the gene symbol in `gene_name` |
| Add a cell type              | add one row per marker gene with its`cell_id`                              |
| Remove a marker or cell type | delete its rows                                                            |

> [!NOTE]
> New cell types must exactly match a Cell Ontology term, because answers are matched through the ontology. Advanced users can add ad hoc cell types by editing the ontology with `pronto`.

<details>
<summary>Other columns in <code>cellrl_harmonized_markers_v1.csv</code></summary>

These record where each marker came from. The reward does not use them.


| Column            | Description                                           |
| ----------------- | ----------------------------------------------------- |
| `cl_cell_name`    | Cell Ontology name for`cell_id` (e.g. `B cell`)       |
| `dataset`         | source:`cellmarker`, `celltypist` or `hubmap <organ>` |
| `cell_name`       | cell type name as given by the source                 |
| `cell_rdfs_label` | Cell Ontology label as given by HuBMAP                |
| `gene_id`         | gene ID from the source (HGNC or Entrez)              |
| `tissue_id`       | UBERON ID of the tissue the marker was reported in    |
| `tissue_name`     | tissue name from the source                           |
| `selection`       | `positive` (all rows are positive markers)            |

</details>

## Reproducibility

The Singularity containers used in the paper are archived on Zenodo: 10.5281/zenodo.24771925

To ensure key package versions are in your environment during regular sessions, use 1) `constraints.txt` to pin key package versions (`pip install . -c constraints.txt`) or 2) the [CellRL container](#containers).

### GPU training packages

GPU packages depend on your hardware, CUDA version and drivers, so they should be independently setup by the user. The `train` extra installs the default PyPI builds of `torch`, `transformers`, `trl`, `peft` and `bitsandbytes`, but it may not match your CUDA version. GRPO training with the default Qwen3-4B config also needs `vllm` and `flash-attn`, which are not included. The supported package containers are CPU only and do not include any training packages. See the paper containers on Zenodo (above) for GPU supported containers, with the aforementioned caveats.
