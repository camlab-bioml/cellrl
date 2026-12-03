from cellrl.rewards.marker.marker_reward import marker_overlap_reward
from cellrl.rewards.format.response_format_reward import format_reward as _format_reward

class CellRLRewardFun:
    """
    Callable reward function for GRPOTrainer.

    Takes a CellRLTrainData instance so all shared data (pseudobulk_tracker,
    deg_tracker, marker_df, cl) is available. Individual reward
    methods use these shared inputs plus any reward-specific parameters passed
    via reward_funs.

    The __call__ method is the combiner: it runs each configured reward,
    multiplies by its weight, and sums the results. GRPOTrainer passes all
    dataset columns as kwargs, including obs_id and obs_col, which are used
    to look up the correct pseudobulk ranks per sample.

    Parameters
    ----------
    train_data  : CellRLTrainData
    reward_funs : list of (name, weight, kwargs) tuples
        name   — matches a _<name> method on this class
        weight — scalar multiplier for that reward's scores
        kwargs — reward-specific keyword arguments

    Usage
    -----
    reward_fn = CellRLRewardFun(
        train_data  = train_data,
        reward_funs = [
            ("marker_overlap", 1.0, {"beta": 2.0}),
            ("format_reward", 0.5, {}),
            ],
        )

    # GRPOTrainer calls:
    #   reward_fn(completions=[...], obs_id=[...], obs_col=[...])

    Adding new reward functions
    ---------------------------
    Add a method _<name>(self, completions, obs_id, obs_col, **reward_kwargs) -> list[float]
    and reference it by name in reward_funs.
    """

    def __init__(self, train_data, reward_funs):
        if not reward_funs:
            raise ValueError("reward_funs must be a non-empty list of (name, weight, kwargs) tuples.")
        if not train_data.pseudobulk_tracker:
            raise ValueError("CellRLTrainData.pseudobulk_tracker is empty.")
        self.train_data = train_data
        self.reward_funs = reward_funs
        self.__name__ = "CellRLRewardFun"

    # ------------------------------------------------------------------
    # Individual reward methods
    # Each takes (completions, obs_id, obs_col, **reward_specific_kwargs)
    # and returns list[float].
    # ------------------------------------------------------------------

    def _marker_overlap(self, completions, obs_id, obs_col, beta=2.0, **kwargs):
        scores = marker_overlap_reward(
            completions=completions,
            obs_ids=obs_id,
            pseudobulk_tracker=self.train_data.pseudobulk_tracker,
            obs_col=obs_col,
            marker_df=self.train_data.marker_df,
            cl=self.train_data.cl,
            beta=beta,
            comparison="groups",
            **kwargs,
        )
        return [s if s is not None else 0.0 for s in scores]

    def _format_reward(self, completions, obs_id=None, obs_col=None, regex_keys=None, **kwargs):
        return _format_reward(
            completions=completions,
            regex_keys=regex_keys,
            **kwargs,
        )
        
    def _lineage_overlap(self, completions, obs_id, obs_col, beta=2.0, alpha=2.0, **kwargs):
        scores = marker_overlap_reward(
            completions=completions,
            obs_ids=obs_id,
            pseudobulk_tracker=self.train_data.pseudobulk_tracker,
            obs_col=obs_col,
            marker_df=self.train_data.marker_df,
            cl=self.train_data.cl,
            beta=beta,
            alpha=alpha,
            comparison="lineage",
            **kwargs,
        )
        return [s if s is not None else 0.0 for s in scores]

    # ------------------------------------------------------------------
    # Combiner
    # ------------------------------------------------------------------

    def __call__(self, completions, obs_id=None, obs_col=None, **kwargs):
        """
        Parameters
        ----------
        completions : list[str]
            Model-generated cell-type strings for the current batch.
        obs_id : list[str]
            Pseudobulk group identifiers — which DEG group each completion
            corresponds to. Supplied from the dataset 'obs_id' column.
        obs_col : list[str]
            Clustering column names — used as keys into pseudobulk_tracker
            to select the correct pseudobulk ranks per sample. Supplied from
            the dataset 'obs_col' column.
        """
        # initialize total score list
        total = [0.0] * len(completions)

        # loop across rewards
        for name, weight, fn_kwargs in self.reward_funs:
            # lookup reward function
            method = getattr(self, f"_{name}")
            # call reward function; outer kwargs (prompts, trainer_state, etc.) merged with reward-specific kwargs
            scores = method(completions, obs_id=obs_id, obs_col=obs_col, **{**kwargs, **fn_kwargs})
            # weight new reward -> sum with any existing reward
            total = [t + weight * s for t, s in zip(total, scores)]

        return total
