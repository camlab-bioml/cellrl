import warnings
import pandas as pd
from cellrl.dm.get_cl_id import get_cl_id, extract_cell_type
from cellrl.dm.get_cell_type_markers import get_cell_type_markers


def score_cell_by_markers(
    obs_id,         # group name that the prediction was made for
    markers,        # markers for predicted cell_id
    pseudobulk_ranks,
    beta = 2,       # penalty on low scores
    ):

    # filter to just markers in the pseudobulk ranks
    markers = list(set([m for m in markers if m in pseudobulk_ranks.columns]))
    if not markers:
        warnings.warn(f"No markers from the provided marker list were found in your pseudobulk dataset across all groups. \nMarkers: {markers}")

        return {"score": None, "dataframe": None}


    # filter to just markers
    cell_type_ranks = pseudobulk_ranks.loc[:,markers].copy()


    # calculate average rank
    cell_type_ranks["avg_score"] = cell_type_ranks.mean(axis=1)

    # final score
    rank_range = max(cell_type_ranks["avg_score"]) - min(cell_type_ranks["avg_score"])
    if rank_range == 0:
        # guards against cases where all ranks are the same
        cell_type_ranks["norm_score"] = 0.0
    else:
        cell_type_ranks["norm_score"] = (
            (cell_type_ranks["avg_score"] - min(cell_type_ranks["avg_score"]))/
            (max(cell_type_ranks["avg_score"]) - min(cell_type_ranks["avg_score"]))
            )**beta

    return {
        "score": cell_type_ranks.loc[obs_id, "norm_score"],
        "dataframe": cell_type_ranks
        }


def score_cell_by_lineage(
    obs_id,          # group name that the prediction was made for
    cl_id,           # CL ID of the predicted cell type
    cl,              # cell ontology object
    marker_df,
    pseudobulk_ranks,
    alpha = 2,       # exponent for lineage-relative score normalization
    beta = 2,        # exponent for marker-based score normalization
    ):

    term = cl[cl_id]

    # get all CL terms in lineage (subclasses + superclasses)
    cl_lineage = list(
        term.subclasses(distance=None, with_self=True).to_set() |
        term.superclasses(distance=None, with_self=True).to_set()
    )
    lineage = {
        x.name: x.id
        for x in cl_lineage
        if x.id.startswith("CL:") and x.id in marker_df["cell_id"].values
    }

    if not lineage:
        return {"score": None, "dataframe": None}

    # score each lineage term by marker overlap
    lineage_scores = {
        lid: score_cell_by_markers(
            obs_id = obs_id,
            markers = set(get_cell_type_markers(marker_df, lid)),
            pseudobulk_ranks = pseudobulk_ranks,
            beta = beta,
        )["score"]
        for lid in lineage.values()
    }

    scores = pd.DataFrame({
        "term": lineage_scores.keys(),
        "orig": lineage_scores.values(),
    }).dropna(subset=["orig"])

    if scores.empty:
        return {"score": None, "dataframe": scores}

    min_score = scores["orig"].min()
    max_score = scores["orig"].max()

    if max_score == min_score:
        scores["norm"] = max_score
    else:
        # min-max scale -> alpha transform -> rescale so max orig score = max value
        scores["norm"] = (
            ((scores["orig"] - min_score) / (max_score - min_score)) ** alpha
        ) * max_score

    term_row = scores.loc[scores["term"] == cl_id, "norm"]
    score = float(term_row.iloc[0]) if not term_row.empty else None

    return {"score": score, "dataframe": scores}


# compare across groups
def marker_overlap_reward(
    completions,
    obs_ids,             # should be equal length to completions
    pseudobulk_tracker,  # dict {obs_col: pseudobulk_ranks_df}
    obs_col,             # list of obs_col keys, one per completion
    comparison,          # "groups" or "lineage"
    marker_df,
    cl,
    beta = 2,
    alpha = 2,
    cell_type_regex = r"cell type:\s*(.+)",
    **kwargs
):
    if len(completions) != len(obs_ids):
        raise ValueError("Completions and obs_ids lists must be same length.")
    if len(completions) != len(obs_col):
        raise ValueError("Completions and obs_col lists must be same length.")
    if comparison not in ["groups", "lineage"]:
        raise ValueError("comparison must be 'groups' or 'lineage'.")

    missing = set(obs_col) - set(pseudobulk_tracker.keys())
    if missing:
        raise ValueError(
            f"obs_col values not found in pseudobulk_tracker: {missing}. "
            f"Available keys: {set(pseudobulk_tracker.keys())}"
        )

    cell_names = [extract_cell_type(c, cell_type_regex) for c in completions]

    cl_ids = [
        get_cl_id(cell, cl)
        for cell in cell_names
    ]

    if comparison == "lineage":
        rewards = [
            (score_cell_by_lineage(
                obs_id = str(group),
                cl_id = cell_id,
                cl = cl,
                marker_df = marker_df,
                pseudobulk_ranks = pseudobulk_tracker[oc],
                alpha = alpha,
                beta = beta,
            )["score"] or 0)
            if cell_id is not None else 0
            for cell_id, group, oc in zip(cl_ids, obs_ids, obs_col)
        ]
    elif comparison == "groups":
        rewards = [
            score_cell_by_markers(
                obs_id = str(group),
                markers = get_cell_type_markers(marker_df, cell_id),
                pseudobulk_ranks = pseudobulk_tracker[oc],
                beta = beta,
                )["score"] if cell_id is not None else 0
            for cell_id, group, oc in zip(cl_ids, obs_ids, obs_col)
        ]

    return rewards
