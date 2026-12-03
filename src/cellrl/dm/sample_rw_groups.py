import numpy as np
import pandas as pd


def random_walk(
    adata,
    n_cells=50,
    min_steps=10,
    max_steps=100,
    obs_key="rw_group",
    seed=20260322,
):
    """
    Perform a single random walk on the KNN graph and label visited cells.

    Samples a seed cell, then walks adata.obsp["connectivities"], collecting all 
    unique cells visited along the path. Adds visited cells to boolean adata.obs col.

    Parameters
    ----------
    adata       : AnnData
        Must have obsp["connectivities"] from sc.pp.neighbors.
    n_cells     : int
        Target number of unique cells to collect. Stopping condition is checked
        after min_steps.
    min_steps   : int
        Minimum number of steps before the n_cells stopping condition is
        checked. Ensures the walk escapes the immediate neighborhood.
    max_steps   : int
        Hard cap on number of steps.
    obs_key     : str
        adata.obs column name to write the boolean group mask into.
    seed        : int
        Random seed.

    Returns
    -------
    adata : AnnData
        With adata.obs[obs_key] added as a boolean Series (True = visited).
    """
    if "connectivities" not in adata.obsp:
        raise ValueError(
            "adata.obsp['connectivities'] not found — run sc.pp.neighbors first."
        )

    rng = np.random.default_rng(seed)
    conn = adata.obsp["connectivities"]

    candidates = np.arange(adata.n_obs)
    current = int(rng.choice(candidates))
    visited_set = set()

    for step in range(max_steps):
        visited_set.add(current)
        neighbors = conn[current].indices
        if len(neighbors) == 0:
            break
        current = int(rng.choice(neighbors))
        if step >= min_steps and len(visited_set) >= n_cells:
            break

    mask = pd.Series(False, index=adata.obs_names)
    mask.iloc[list(visited_set)] = True
    adata.obs[obs_key] = mask

    return adata
