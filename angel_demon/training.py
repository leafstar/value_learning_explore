"""Training loop for fixed-policy Monte Carlo value learning.

The policy is fixed by the environment sampler.  Training only updates the
critic/value learner.  For every sampled trajectory, every visited prefix is
trained toward the final reward of that trajectory.
"""

from typing import Dict, List, Tuple

import numpy as np

from .config import Config
from .environment import mode_seed, sampler_for
from .learners import ValueLearner
from .metrics import explained_variance, rms_error, subgroup_rms_errors
from .types import CurvePoint, DiagnosticPoint, State


def make_validation_samples(cfg: Config, mode: str) -> List[Tuple[State, int]]:
    """Create held-out prefix/return samples for explained variance.

    Explained variance is computed against sampled terminal returns, not against
    the analytic true value.  It is included because value-function diagnostics
    in RLHF/PPO-style workflows often report this quantity.
    """
    rng = np.random.default_rng(mode_seed(cfg.seed, mode, offset=1_000_000))
    sample_episode = sampler_for(mode)
    samples: List[Tuple[State, int]] = []
    for _ in range(cfg.validation_episodes):
        trajectory, reward = sample_episode(rng, cfg.horizon, cfg.demon_prob)
        samples.extend((state, reward) for state in trajectory)
    return samples


def run_learning(
    cfg: Config,
    mode: str,
    learner: ValueLearner,
    truth: Dict[State, float],
    weights: Dict[State, float],
) -> Tuple[ValueLearner, List[CurvePoint], List[DiagnosticPoint]]:
    """Train one learner in one environment mode.

    The returned curve contains tuples:

        (episode, weighted_rms_true_value_error, explained_variance, visited_states)

    The RMS error uses the analytic true-value table and expected state-update
    counts.  ``visited_states`` is useful for diagnosing tabular coverage.
    """
    rng = np.random.default_rng(mode_seed(cfg.seed, mode))
    sample_episode = sampler_for(mode)
    validation_samples = make_validation_samples(cfg, mode)

    # Record the initial error before any learning has happened.
    initial_total_rms = rms_error(learner.predict, truth, weights)
    initial_all_a_rms, initial_d_rms = subgroup_rms_errors(
        learner.predict, truth, weights
    )
    initial_ev = explained_variance(learner.predict, validation_samples)

    curve = [(0, initial_total_rms, initial_ev, 0)]
    diagnostic_curve = [
        (0, initial_total_rms, initial_all_a_rms, initial_d_rms, initial_ev, 0)
    ]
    visited = set()

    for episode in range(1, cfg.episodes + 1):
        trajectory, reward = sample_episode(rng, cfg.horizon, cfg.demon_prob)

        # Monte Carlo return regression: all prefixes in this trajectory see
        # the same final reward target.
        learner.update(trajectory, reward)
        visited.update(trajectory)

        if episode % cfg.eval_every == 0:
            total_rms = rms_error(learner.predict, truth, weights)
            all_a_rms, d_rms = subgroup_rms_errors(learner.predict, truth, weights)
            ev = explained_variance(learner.predict, validation_samples)
            visited_count = len(visited)
            curve.append((episode, total_rms, ev, visited_count))
            diagnostic_curve.append(
                (episode, total_rms, all_a_rms, d_rms, ev, visited_count)
            )

    return learner, curve, diagnostic_curve
