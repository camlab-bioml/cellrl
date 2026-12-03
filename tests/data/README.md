# Test data

- `tiny500.h5ad`: 500 random cells from Tabula Sapiens blood (CELLxGENE Census 2025-11-08), after `examples/preprocess_cellxgene_data.py`. Genes not detected in these cells are removed.
- `cl.owl.gz`: Cell Ontology release 2025-12-17 (http://purl.obolibrary.org/obo/cl/releases/2025-12-17/cl.owl), gzipped. Licensed under CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/).
- `reference/prompts/`: output of `examples/create_training_prompts.py` on `tiny500.h5ad` (`--tissue blood --resolutions 1.0 --seeds 0 --n_genes 10 --n_rw_groups 1`).
- `reference/reward_config.json`: copy of original `examples/configs/reward_config.json` used to make `reference/rewards.csv`.
- `reference/rewards.csv`: rewards from `reference/reward_config.json` for 3 completions on every prompt in `reference/prompts/`.

References were generated with the paper's container (grpo.sif).
