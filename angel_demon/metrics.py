"""Evaluation metrics for learned value functions."""

from typing import Callable, Dict, Sequence, Tuple

import numpy as np

from .types import State


def _predict_many(
    predict: Callable[[State], float],
    states: Sequence[State],
) -> np.ndarray:
    """Use a learner's vectorized predictor when ``predict`` is a bound method."""
    owner = getattr(predict, "__self__", None)
    if owner is not None and hasattr(owner, "predict_many"):
        return owner.predict_many(states)
    return np.array([predict(state) for state in states], dtype=np.float64)


def rms_error(
    predict: Callable[[State], float],
    truth: Dict[State, float],
    weights: Dict[State, float],
) -> float:
    """Update-weighted RMS error against the analytic true value.

    This is the y-axis of the main plot:

        sqrt( sum_s w(s) * (V_hat(s) - V*(s))^2 / sum_s w(s) )

    ``weights`` are expected state-update counts per episode.  A state with
    weight 0.8 is updated 0.8 times per sampled episode on average; the
    denominator ``sum_s w(s)`` is the expected total number of state updates per
    episode.  This means the fixed-length and early-termination curves are
    evaluated on different state sets:

    - fixed_length: all histories of length 0..T
    - early_termination: only states reachable before/at first Demon
    """
    states = []
    true_values = []
    state_weights = []
    for state, value in truth.items():
        weight = weights.get(state, 0.0)
        if weight == 0.0:
            continue
        states.append(state)
        true_values.append(value)
        state_weights.append(weight)

    if not states:
        return 0.0

    predictions = _predict_many(predict, states)
    targets = np.array(true_values, dtype=np.float64)
    weight_array = np.array(state_weights, dtype=np.float64)
    weighted_sq = weight_array * (predictions - targets) ** 2
    return float(np.sqrt(weighted_sq.sum() / weight_array.sum()))


def filtered_rms_error(
    predict: Callable[[State], float],
    truth: Dict[State, float],
    weights: Dict[State, float],
    keep_state: Callable[[State], bool],
) -> float:
    """Update-weighted RMS error restricted to a subgroup of states.

    This is used for diagnostics:

    - all-A states: prefixes that do not yet contain Demon
    - D-containing states: prefixes that already contain Demon

    The subgroup split helps explain why early-stop curves can be noisier:
    early-stop puts much more evaluation weight on all-A prefixes, whose Monte
    Carlo returns still have future randomness.
    """
    subgroup_truth = {state: value for state, value in truth.items() if keep_state(state)}
    subgroup_weights = {
        state: weight for state, weight in weights.items() if keep_state(state)
    }
    if not subgroup_truth:
        return 0.0
    return rms_error(predict, subgroup_truth, subgroup_weights)


def subgroup_rms_errors(
    predict: Callable[[State], float],
    truth: Dict[State, float],
    weights: Dict[State, float],
) -> Tuple[float, float]:
    """Return RMS errors for all-A states and D-containing states."""
    all_a_rms = filtered_rms_error(
        predict,
        truth,
        weights,
        keep_state=lambda state: "D" not in state,
    )
    d_containing_rms = filtered_rms_error(
        predict,
        truth,
        weights,
        keep_state=lambda state: "D" in state,
    )
    return all_a_rms, d_containing_rms


def explained_variance(
    predict: Callable[[State], float],
    validation_samples: Sequence[Tuple[State, int]],
) -> float:
    """Explained variance of sampled returns by value predictions.

    EV = 1 - Var(R - V(s)) / Var(R)

    This is not the main plot axis, but it is saved in the CSV files because it
    is a common critic diagnostic.  Values near 1 are good, near 0 mean little
    explanatory power, and negative values mean worse than a constant baseline.
    """
    targets = np.array([reward for _, reward in validation_samples], dtype=np.float64)
    states = [state for state, _ in validation_samples]
    predictions = _predict_many(predict, states)
    target_var = float(np.var(targets))
    if target_var <= 1e-12:
        return 0.0
    return float(1.0 - np.var(targets - predictions) / target_var)
