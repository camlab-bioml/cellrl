import os
import pickle


class CellRLTrainData:
    """
    Loads and bundles all data needed for a CellRL GRPO training run.

    Reads pre-computed prompt outputs and also loads the marker reference,
    cell ontology, and run-level config so that CellRLRewardFun has a single
    object to pull from.

    Parameters
    ----------
    prompt_dir      : str
        Path directly to the prompt directory containing prompt_df.csv,
        deg_tracker.pkl, and pseudobulk_tracker.pkl
    marker_fn       : str
        Path to marker CSV (e.g. cellrl_harmonized_markers_v1.csv).
    cl_fn           : str
        Path to Cell Ontology .owl file.

    Attributes
    ----------
    prompt_dataset    : datasets.Dataset  — prompt, obs_id, obs_col per row
    deg_tracker       : dict {obs_col: deg_df}
    pseudobulk_tracker: dict {obs_col: pseudobulk_ranks}
    marker_df         : pd.DataFrame
    cl                : pronto.Ontology
    """

    def __init__(
        self,
        prompt_dir,
        marker_fn,
        cl_fn,
    ):
        import pandas as pd
        import pronto
        from datasets import load_dataset

        with open(os.path.join(prompt_dir, "deg_tracker.pkl"), "rb") as f:
            self.deg_tracker = pickle.load(f)

        with open(os.path.join(prompt_dir, "pseudobulk_tracker.pkl"), "rb") as f:
            self.pseudobulk_tracker = pickle.load(f)

        self.prompt_dataset = load_dataset(
            "csv",
            data_files=os.path.join(prompt_dir, "prompt_df.csv"),
            split="train",
        )

        self.marker_df = pd.read_csv(marker_fn)

        self.cl = pronto.Ontology(cl_fn)
