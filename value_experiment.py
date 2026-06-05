"""Command-line entrypoint for the Angel/Demon value-learning experiment.

The package under ``angel_demon/`` contains the actual experiment logic.  This
file intentionally stays thin: it parses command-line arguments, constructs the
two environment settings and three value learners, runs the training loops, and
writes summaries/plots.

The main conceptual comparison is:

1. trajectory-level fixed-length terminal reward
2. early-stop immediate termination reward

The tabular, linear-prefix, and neural-prefix learners are a secondary
comparison showing how the same feedback behaves under different value-function
representations.
"""

import argparse
from dataclasses import replace
from pathlib import Path
from typing import Dict, List, Tuple

from angel_demon.config import Config
from angel_demon.environment import EARLY_TERMINATION, FIXED_LENGTH, MODES, all_histories
from angel_demon.learners import (
    LinearPrefixMCLearner,
    NeuralPrefixMCLearner,
    TabularMCLearner,
    ValueLearner,
)
from angel_demon.reporting import (
    plot_multiseed_curves,
    plot_multiseed_subgroup_curves,
    save_probe_values,
    save_true_values,
    write_curve,
    write_diagnostic_curve,
    write_multiseed_summary,
)
from angel_demon.training import run_learning
from angel_demon.true_value import (
    analytic_values,
    state_distribution_early,
    state_distribution_fixed,
)
from angel_demon.types import CurvePoint, DiagnosticPoint, State


LEARNERS = ("tabular", "linear_prefix", "neural_prefix")
MODE_LABELS = {
    FIXED_LENGTH: "trajectory-level",
    EARLY_TERMINATION: "early-stop",
}
LEARNER_LABELS = {
    "tabular": "tabular",
    "linear_prefix": "linear-prefix",
    "neural_prefix": "neural-prefix",
}
CURVE_COLORS = {
    # Cool colors = fixed-length delayed trajectory feedback.
    (FIXED_LENGTH, "tabular"): "#2563EB",  # blue
    (FIXED_LENGTH, "linear_prefix"): "#0891B2",  # cyan
    (FIXED_LENGTH, "neural_prefix"): "#7C3AED",  # purple
    # Warm colors = early-stop immediate feedback.
    (EARLY_TERMINATION, "tabular"): "#EA580C",  # orange
    (EARLY_TERMINATION, "linear_prefix"): "#CA8A04",  # yellow/amber
    (EARLY_TERMINATION, "neural_prefix"): "#DC2626",  # red
}
LEARNER_LINESTYLES = {
    "tabular": "-",
    "linear_prefix": "--",
    # Explicit dash-dot pattern: long dash + dot.  The default "-." legend
    # handle is too short to make the neural-network style obvious.
    "neural_prefix": (0, (6, 2, 1, 2)),
}
PROBE_STATE = "AAAD"


def parse_args() -> Config:
    """Parse CLI flags into a frozen Config object.

    The defaults live in ``angel_demon/config.py`` so that the experiment
    settings can be inspected without reading the entrypoint.  Every field can
    still be overridden from the command line for quick sweeps, for example:

        python value_experiment.py --horizon 16 --episodes 50000
    """
    parser = argparse.ArgumentParser()
    parser.add_argument("--horizon", type=int, default=Config.horizon)
    parser.add_argument("--demon-prob", type=float, default=Config.demon_prob)
    parser.add_argument("--episodes", type=int, default=Config.episodes)
    parser.add_argument("--eval-every", type=int, default=Config.eval_every)
    parser.add_argument("--alpha", type=float, default=Config.alpha)
    parser.add_argument("--linear-alpha", type=float, default=Config.linear_alpha)
    parser.add_argument("--neural-alpha", type=float, default=Config.neural_alpha)
    parser.add_argument(
        "--neural-hidden-dim", type=int, default=Config.neural_hidden_dim
    )
    parser.add_argument(
        "--validation-episodes", type=int, default=Config.validation_episodes
    )
    parser.add_argument("--smooth-window", type=int, default=Config.smooth_window)
    parser.add_argument("--num-seeds", type=int, default=Config.num_seeds)
    parser.add_argument("--seed", type=int, default=Config.seed)
    parser.add_argument("--outdir", type=Path, default=Config.outdir)
    args = parser.parse_args()

    return Config(
        horizon=args.horizon,
        demon_prob=args.demon_prob,
        episodes=args.episodes,
        eval_every=args.eval_every,
        alpha=args.alpha,
        linear_alpha=args.linear_alpha,
        neural_alpha=args.neural_alpha,
        neural_hidden_dim=args.neural_hidden_dim,
        validation_episodes=args.validation_episodes,
        smooth_window=args.smooth_window,
        num_seeds=args.num_seeds,
        seed=args.seed,
        outdir=args.outdir,
    )


def make_learners(cfg: Config) -> Dict[str, ValueLearner]:
    """Create fresh learner instances for one environment mode.

    Each mode gets its own tabular, linear, and neural critic.  We do not reuse
    learners across modes because the point is to compare the two
    data-generating processes independently.
    """
    return {
        "tabular": TabularMCLearner(cfg.alpha),
        "linear_prefix": LinearPrefixMCLearner(cfg.horizon, cfg.linear_alpha),
        "neural_prefix": NeuralPrefixMCLearner(
            cfg.horizon,
            cfg.neural_alpha,
            cfg.neural_hidden_dim,
            cfg.seed,
        ),
    }


def build_truth_and_weights(
    cfg: Config,
) -> Tuple[Dict[str, Dict[State, float]], Dict[str, Dict[State, float]]]:
    """Build analytic values and on-policy evaluation weights.

    ``truths`` contains V*(s), the exact expected terminal reward from each
    history state under the fixed policy.  ``weights`` contains the expected
    number of updates for each state per sampled episode.  The RMS metric uses
    these weights, so the plotted error is weighted by the state-update stream,
    not by the number of trajectories containing each state.

    Important caveat:
    - fixed_length evaluates all histories of length 0..T.
    - early_termination evaluates only states reachable before/at first Demon.
    """
    states = all_histories(cfg.horizon)
    fixed_truth, early_truth = analytic_values(states, cfg.horizon, cfg.demon_prob)
    truths = {
        FIXED_LENGTH: fixed_truth,
        EARLY_TERMINATION: early_truth,
    }
    weights = {
        FIXED_LENGTH: state_distribution_fixed(cfg.horizon, cfg.demon_prob),
        EARLY_TERMINATION: state_distribution_early(cfg.horizon, cfg.demon_prob),
    }
    return truths, weights


def run_all_experiments(
    cfg: Config,
    truths: Dict[str, Dict[State, float]],
    weights: Dict[str, Dict[State, float]],
) -> Tuple[
    Dict[Tuple[str, str], ValueLearner],
    Dict[Tuple[str, str], List[CurvePoint]],
    Dict[Tuple[str, str], List[DiagnosticPoint]],
]:
    """Run every mode/learner pair and write raw/diagnostic curve CSVs."""
    trained: Dict[Tuple[str, str], ValueLearner] = {}
    curves: Dict[Tuple[str, str], List[CurvePoint]] = {}
    diagnostic_curves: Dict[Tuple[str, str], List[DiagnosticPoint]] = {}

    for mode in MODES:
        for learner_name, learner in make_learners(cfg).items():
            trained_learner, curve, diagnostic_curve = run_learning(
                cfg, mode, learner, truths[mode], weights[mode]
            )
            trained[(mode, learner_name)] = trained_learner
            curves[(mode, learner_name)] = curve
            diagnostic_curves[(mode, learner_name)] = diagnostic_curve
            write_curve(cfg.outdir / f"{mode}_{learner_name}_curve.csv", curve)
            write_diagnostic_curve(
                cfg.outdir / f"{mode}_{learner_name}_diagnostic_curve.csv",
                diagnostic_curve,
            )

    return trained, curves, diagnostic_curves


def run_multiseed_experiments(
    cfg: Config,
    truths: Dict[str, Dict[State, float]],
    weights: Dict[str, Dict[State, float]],
) -> Tuple[
    Dict[Tuple[str, str], List[List[CurvePoint]]],
    Dict[Tuple[str, str], List[List[DiagnosticPoint]]],
]:
    """Run repeated seeds for mean +/- std plots.

    This intentionally reruns the same mode/learner combinations with
    different base seeds.  All figures are generated from these multi-seed
    curves.  The single-seed curves are still written to CSV for debugging and
    for the human-readable probe-state summary.
    """
    multiseed_curves: Dict[Tuple[str, str], List[List[CurvePoint]]] = {
        (mode, learner_name): [] for mode in MODES for learner_name in LEARNERS
    }
    multiseed_diagnostic_curves: Dict[
        Tuple[str, str], List[List[DiagnosticPoint]]
    ] = {(mode, learner_name): [] for mode in MODES for learner_name in LEARNERS}

    for seed_index in range(max(1, cfg.num_seeds)):
        seed_cfg = replace(cfg, seed=cfg.seed + 10_000 * seed_index)
        for mode in MODES:
            for learner_name, learner in make_learners(seed_cfg).items():
                _, curve, diagnostic_curve = run_learning(
                    seed_cfg, mode, learner, truths[mode], weights[mode]
                )
                multiseed_curves[(mode, learner_name)].append(curve)
                multiseed_diagnostic_curves[(mode, learner_name)].append(
                    diagnostic_curve
                )

    return multiseed_curves, multiseed_diagnostic_curves


def save_outputs(
    cfg: Config,
    truths: Dict[str, Dict[State, float]],
    trained: Dict[Tuple[str, str], ValueLearner],
    curves: Dict[Tuple[str, str], List[CurvePoint]],
    diagnostic_curves: Dict[Tuple[str, str], List[DiagnosticPoint]],
    multiseed_curves: Dict[Tuple[str, str], List[List[CurvePoint]]],
    multiseed_diagnostic_curves: Dict[Tuple[str, str], List[List[DiagnosticPoint]]],
) -> None:
    """Write summary tables and the combined matplotlib figure."""
    save_true_values(
        cfg.outdir / "true_values.csv",
        truths[FIXED_LENGTH],
        truths[EARLY_TERMINATION],
    )
    save_probe_values(cfg.outdir / "probe_values.csv", PROBE_STATE, trained, truths)
    multiseed_specs = [
        (
            f"{MODE_LABELS[mode]} / {LEARNER_LABELS[learner_name]}",
            multiseed_curves[(mode, learner_name)],
            CURVE_COLORS[(mode, learner_name)],
            LEARNER_LINESTYLES[learner_name],
        )
        for mode in MODES
        for learner_name in LEARNERS
    ]
    multiseed_diagnostic_specs = [
        (
            f"{MODE_LABELS[mode]} / {LEARNER_LABELS[learner_name]}",
            multiseed_diagnostic_curves[(mode, learner_name)],
            CURVE_COLORS[(mode, learner_name)],
            LEARNER_LINESTYLES[learner_name],
        )
        for mode in MODES
        for learner_name in LEARNERS
    ]
    write_multiseed_summary(cfg.outdir / "multiseed_total_rms.csv", multiseed_specs)
    # Main figure: total RMS mean +/- std across random seeds.
    plot_multiseed_curves(
        multiseed_specs,
        cfg.outdir / "learning_curves.png",
        cfg.outdir / "learning_curves.svg",
        smooth_window=cfg.smooth_window,
        title=f"Total RMS across {max(1, cfg.num_seeds)} random seeds",
    )
    plot_multiseed_subgroup_curves(
        multiseed_diagnostic_specs,
        cfg.outdir / "subgroup_rms_curves.png",
        cfg.outdir / "subgroup_rms_curves.svg",
        smooth_window=cfg.smooth_window,
    )


def print_summary(
    cfg: Config,
    truths: Dict[str, Dict[State, float]],
    trained: Dict[Tuple[str, str], ValueLearner],
) -> None:
    """Print a compact terminal summary after the run finishes."""
    print(f"horizon={cfg.horizon}, demon_prob={cfg.demon_prob}, episodes={cfg.episodes}")
    print(f"total fixed-length states: {len(truths[FIXED_LENGTH])}")
    print(f"reachable early-termination states: {len(truths[EARLY_TERMINATION])}")

    if len(PROBE_STATE) > cfg.horizon:
        print(f"probe state {PROBE_STATE} is longer than horizon={cfg.horizon}")
        print(f"saved outputs to {cfg.outdir.resolve()}")
        return

    print(f"true V_fixed({PROBE_STATE}) = {truths[FIXED_LENGTH][PROBE_STATE]:.1f}")
    print(f"true V_early({PROBE_STATE}) = {truths[EARLY_TERMINATION][PROBE_STATE]:.1f}")
    for mode in MODES:
        for learner_name in LEARNERS:
            learner = trained[(mode, learner_name)]
            print(
                f"learned V_{mode}_{learner_name}({PROBE_STATE}) = "
                f"{learner.predict(PROBE_STATE):.3f}"
            )
    print(f"saved outputs to {cfg.outdir.resolve()}")


def main() -> None:
    """Run the full experiment from CLI config to output files."""
    cfg = parse_args()
    cfg.outdir.mkdir(parents=True, exist_ok=True)

    truths, weights = build_truth_and_weights(cfg)
    trained, curves, diagnostic_curves = run_all_experiments(cfg, truths, weights)
    multiseed_curves, multiseed_diagnostic_curves = run_multiseed_experiments(
        cfg, truths, weights
    )
    save_outputs(
        cfg,
        truths,
        trained,
        curves,
        diagnostic_curves,
        multiseed_curves,
        multiseed_diagnostic_curves,
    )
    print_summary(cfg, truths, trained)


if __name__ == "__main__":
    main()
