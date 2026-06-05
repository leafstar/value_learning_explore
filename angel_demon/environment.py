"""Environment generation for the Angel/Demon history-state experiment.

This module is deliberately small.  It only defines the two sampling processes:

1. ``fixed_length``:
   The trajectory always runs for exactly T steps.  Reward is assigned only at
   the end based on whether any Demon occurred.

2. ``early_termination``:
   The trajectory stops as soon as a Demon is observed and immediately receives
   reward -1.  If T Angels are observed, it receives +1.

Both settings use the same fixed policy:

    P(D) = demon_prob
    P(A) = 1 - demon_prob

The state representation is the full observed history string, e.g. "", "A",
"AAD", "AAAD".
"""

from itertools import product
from typing import Callable, List, Tuple

import numpy as np

from .types import State, Trajectory


FIXED_LENGTH = "fixed_length"
EARLY_TERMINATION = "early_termination"
MODES = (FIXED_LENGTH, EARLY_TERMINATION)


def all_histories(horizon: int) -> List[State]:
    """Enumerate every A/D history string of length 0..horizon.

    For horizon T, this returns 1 + 2 + ... + 2^T = 2^(T+1)-1 states.
    The fixed-length setting uses this full set for true-value tables.
    """
    states = [""]
    for length in range(1, horizon + 1):
        states.extend("".join(bits) for bits in product("AD", repeat=length))
    return states


def terminal_reward(history: State) -> int:
    """Return the terminal reward for a completed history."""
    return -1 if "D" in history else 1


def is_reachable_early_state(state: State) -> bool:
    """Return whether a state can be visited under early termination.

    Before the first Demon, the only possible prefixes are all-A strings.  When
    a Demon occurs, the episode stops immediately, so the only D-containing
    reachable states have exactly one D and it must be the final character.
    """
    return "D" not in state or state.endswith("D") and state.count("D") == 1


def sample_fixed_length_episode(
    rng: np.random.Generator, horizon: int, demon_prob: float
) -> Tuple[Trajectory, int]:
    """Sample one fixed-length trajectory and its terminal reward.

    A Demon does not stop the episode in this setting.  That means histories
    such as "AADA" and "DAAA" can be visited, and they are all ultimately
    doomed to reward -1 because the history already contains D.
    """
    history = ""
    trajectory = [history]
    for _ in range(horizon):
        tile = "D" if rng.random() < demon_prob else "A"
        history += tile
        trajectory.append(history)
    return trajectory, terminal_reward(history)


def sample_early_termination_episode(
    rng: np.random.Generator, horizon: int, demon_prob: float
) -> Tuple[Trajectory, int]:
    """Sample one trajectory that stops immediately on the first Demon."""
    history = ""
    trajectory = [history]
    for _ in range(horizon):
        tile = "D" if rng.random() < demon_prob else "A"
        history += tile
        trajectory.append(history)
        if tile == "D":
            return trajectory, -1
    return trajectory, 1


def sampler_for(mode: str) -> Callable[[np.random.Generator, int, float], Tuple[Trajectory, int]]:
    """Return the episode sampler associated with an environment mode."""
    if mode == FIXED_LENGTH:
        return sample_fixed_length_episode
    if mode == EARLY_TERMINATION:
        return sample_early_termination_episode
    raise ValueError(f"unknown mode: {mode}")


def mode_seed(seed: int, mode: str, offset: int = 0) -> int:
    """Derive deterministic but distinct RNG seeds for each mode.

    This avoids accidentally reusing exactly the same random stream for the two
    environment settings while still making runs reproducible from one base
    seed.
    """
    mode_offset = 0 if mode == FIXED_LENGTH else 100_000
    return seed + mode_offset + offset
