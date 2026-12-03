import re
import numpy as np

regex_dict = {
    "reasoning": re.compile("reasoning:", re.IGNORECASE),
    "cell": re.compile("cell type:", re.IGNORECASE)
}

def format_reward(
    completions: list[str],
    regex_keys: list[str] = None,
    **kwargs
    ):
    
    # set defaults
    if regex_keys is None:
        regex_keys = ["cell", "reasoning"]
    
    # filter to only requested regex 
    format_regex = {
        k:v
        for k, v in regex_dict.items()
        if k in regex_keys
        }
        
    def reward_fun(completion, format_regex):
        return np.mean(
            [
                int(bool(pattern.search(completion)))
                for pattern in format_regex.values()
                ]
            )

    rewards = [
        reward_fun(
            c,
            format_regex)
        for c in completions
    ]

    return rewards
