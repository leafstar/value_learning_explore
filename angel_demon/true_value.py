"""Analytic true values and expected update-count evaluation weights.

The toy problem is simple enough that V*(history) can be computed exactly.
This is useful because the plotted learning curves measure error to the true
value, not just regression loss on sampled returns.

For any history containing D:

    V*(history) = -1

For an all-A prefix of length t:

    V*(A^t) = 2 * (1 - p_D)^(T - t) - 1

because success requires every remaining tile to be A.
"""

from itertools import product
from typing import Dict, Iterable, Tuple

from .environment import is_reachable_early_state
from .types import State


def true_value_fixed_length(state: State, horizon: int, demon_prob: float) -> float:
    """Expected final reward after exactly ``horizon`` tiles are observed."""
    if "D" in state:
        return -1.0

    remaining = horizon - len(state)
    if remaining <= 0:
        return 1.0

    # If the current prefix is all-A, success requires all remaining positions
    # to also be A.  The reward is +1 on success and -1 otherwise.
    prob_all_angel = (1.0 - demon_prob) ** remaining
    return prob_all_angel * 1.0 + (1.0 - prob_all_angel) * -1.0


def true_value_early_termination(state: State, horizon: int, demon_prob: float) -> float:
    """Expected reward when touching Demon terminates immediately.

    For reachable states, the formula is the same as fixed_length:
    D-containing states are terminal failures, and all-A prefixes need all
    remaining tiles to be A.  The difference between the settings is the set of
    states that can be reached/evaluated, not the value of reachable prefixes.
    """
    if "D" in state:
        return -1.0
    if len(state) >= horizon:
        return 1.0
    return true_value_fixed_length(state, horizon, demon_prob)


def analytic_values(
    states: Iterable[State], horizon: int, demon_prob: float
) -> Tuple[Dict[State, float], Dict[State, float]]:
    """Return true-value tables for fixed-length and early-stop settings."""
    fixed = {
        state: true_value_fixed_length(state, horizon, demon_prob)
        for state in states
        if len(state) <= horizon
    }
    early = {
        state: true_value_early_termination(state, horizon, demon_prob)
        for state in states
        if is_reachable_early_state(state)
    }
    return fixed, early


def state_distribution_fixed(horizon: int, demon_prob: float) -> Dict[State, float]:
    """Expected update count for each history state in fixed-length episodes.

    A history state appears at most once in an episode, so its expected update
    count is equal to the probability of generating exactly that prefix under
    the fixed Bernoulli policy:

        p_D^(#D) * (1-p_D)^(#A)

    The RMS denominator sums these weights, giving the expected total number of
    state updates per sampled episode.
    """
    weights = {"": 1.0}
    for length in range(1, horizon + 1):
        for bits in product("AD", repeat=length):
            state = "".join(bits)
            d_count = state.count("D")
            prob = (demon_prob**d_count) * ((1.0 - demon_prob) ** (length - d_count))
            weights[state] = prob
    return weights


def state_distribution_early(horizon: int, demon_prob: float) -> Dict[State, float]:
    """Expected update count for each reachable state under early termination.

    For example, ``A`` has weight ``1-p_D`` because it is updated in every
    episode whose first tile is Angel.  Its fraction inside the aggregate RMS is
    this weight divided by the expected total number of state updates.
    """
    weights = {"": 1.0}
    for length in range(1, horizon + 1):
        all_a = "A" * length
        weights[all_a] = (1.0 - demon_prob) ** length
        terminal_d = "A" * (length - 1) + "D"
        weights[terminal_d] = (1.0 - demon_prob) ** (length - 1) * demon_prob
    return weights
