"""Output helpers: CSV writing and matplotlib plotting."""

import os
from pathlib import Path
from typing import Dict, Sequence, Tuple

import numpy as np

# Keep matplotlib cache inside the workspace.  This avoids permission warnings
# from trying to write to the user-level matplotlib directory.
MPL_CACHE_DIR = Path(".matplotlib_cache")
MPL_CACHE_DIR.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(MPL_CACHE_DIR.resolve()))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .learners import ValueLearner
from .types import CurvePoint, DiagnosticPoint, State


def rolling_average(values: Sequence[float], window: int) -> list[float]:
    """Centered rolling average used only for plotting smoother trend lines."""
    if window <= 1:
        return [float(value) for value in values]

    smoothed = []
    half_window = window // 2
    for index in range(len(values)):
        start = max(0, index - half_window)
        end = min(len(values), index + half_window + 1)
        smoothed.append(float(sum(values[start:end]) / (end - start)))
    return smoothed


def write_curve(path: Path, curve: Sequence[CurvePoint]) -> None:
    """Write one raw learning curve to CSV."""
    with path.open("w", encoding="utf-8") as handle:
        handle.write("episode,rms_true_value_error,explained_variance,visited_states\n")
        for episode, error, ev, visited in curve:
            handle.write(f"{episode},{error:.8f},{ev:.8f},{visited}\n")


def write_diagnostic_curve(path: Path, curve: Sequence[DiagnosticPoint]) -> None:
    """Write total, all-A, and D-containing RMS diagnostics to CSV."""
    with path.open("w", encoding="utf-8") as handle:
        handle.write(
            "episode,total_rms,all_a_rms,d_containing_rms,"
            "explained_variance,visited_states\n"
        )
        for episode, total, all_a, d_containing, ev, visited in curve:
            handle.write(
                f"{episode},{total:.8f},{all_a:.8f},{d_containing:.8f},"
                f"{ev:.8f},{visited}\n"
            )


def plot_curves(
    curves: Sequence[Tuple[str, Sequence[CurvePoint], str, str]],
    png_path: Path,
    svg_path: Path,
    smooth_window: int = 9,
) -> None:
    """Plot raw and smoothed RMS curves.

    The raw curves are drawn as thin transparent lines.  The rolling-average
    curves are drawn thicker so that the main trend is easy to see without
    hiding the high variance in the underlying learning signal.
    """
    fig, ax = plt.subplots(figsize=(9, 5.4), dpi=160)
    fig.patch.set_facecolor("#f8fafc")
    ax.set_facecolor("#fbfdff")

    for label, curve, color, linestyle in curves:
        episodes = [point[0] for point in curve]
        errors = [point[1] for point in curve]
        smoothed_errors = rolling_average(errors, smooth_window)

        ax.plot(
            episodes,
            errors,
            color=color,
            linestyle=linestyle,
            linewidth=0.6,
            alpha=0.16,
        )
        ax.plot(
            episodes,
            smoothed_errors,
            label=label,
            color=color,
            linestyle=linestyle,
            linewidth=2.0,
        )

    ax.set_title("Fixed-policy value learning")
    ax.set_xlabel("Episode")
    ax.set_ylabel("Update-weighted RMS error to true value")
    ax.grid(True, color="#dbe3ec", linewidth=0.8, alpha=0.55)
    ax.legend(
        loc="upper right",
        handlelength=3.8,
        frameon=True,
        framealpha=0.92,
        facecolor="white",
        edgecolor="#d1d5db",
    )
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#64748b")
    ax.spines["bottom"].set_color("#64748b")
    fig.tight_layout()
    fig.savefig(png_path)
    fig.savefig(svg_path)
    plt.close(fig)


def plot_subgroup_curves(
    curves: Sequence[Tuple[str, Sequence[DiagnosticPoint], str, str]],
    png_path: Path,
    svg_path: Path,
    smooth_window: int = 9,
) -> None:
    """Plot all-A and D-containing RMS curves in separate panels."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), dpi=160, sharex=True)
    fig.patch.set_facecolor("#f8fafc")

    panels = [
        ("All-A states", 2),
        ("D-containing states", 3),
    ]
    for ax, (title, value_index) in zip(axes, panels):
        ax.set_facecolor("#fbfdff")
        for label, curve, color, linestyle in curves:
            episodes = [point[0] for point in curve]
            values = [point[value_index] for point in curve]
            smoothed_values = rolling_average(values, smooth_window)

            ax.plot(
                episodes,
                values,
                color=color,
                linestyle=linestyle,
                linewidth=0.6,
                alpha=0.16,
            )
            ax.plot(
                episodes,
                smoothed_values,
                label=label,
                color=color,
                linestyle=linestyle,
                linewidth=1.8,
            )

        ax.set_title(title)
        ax.set_xlabel("Episode")
        ax.grid(True, color="#dbe3ec", linewidth=0.8, alpha=0.55)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_color("#64748b")
        ax.spines["bottom"].set_color("#64748b")

    axes[0].set_ylabel("Update-weighted RMS error to true value")
    axes[1].legend(
        loc="upper right",
        handlelength=3.8,
        frameon=True,
        framealpha=0.92,
        facecolor="white",
        edgecolor="#d1d5db",
    )
    fig.tight_layout()
    fig.savefig(png_path)
    fig.savefig(svg_path)
    plt.close(fig)


def write_multiseed_summary(
    path: Path,
    curves: Sequence[Tuple[str, Sequence[Sequence[CurvePoint]], str, str]],
) -> None:
    """Write mean/std total RMS across random seeds."""
    with path.open("w", encoding="utf-8") as handle:
        handle.write("label,episode,mean_total_rms,std_total_rms,num_seeds\n")
        for label, seed_curves, _, _ in curves:
            if not seed_curves:
                continue
            episodes = [point[0] for point in seed_curves[0]]
            values = np.array(
                [[point[1] for point in curve] for curve in seed_curves],
                dtype=np.float64,
            )
            means = values.mean(axis=0)
            stds = values.std(axis=0)
            for episode, mean, std in zip(episodes, means, stds):
                handle.write(
                    f"{label},{episode},{mean:.8f},{std:.8f},{len(seed_curves)}\n"
                )


def plot_multiseed_curves(
    curves: Sequence[Tuple[str, Sequence[Sequence[CurvePoint]], str, str]],
    png_path: Path,
    svg_path: Path,
    smooth_window: int = 9,
    title: str = "Total RMS across random seeds",
) -> None:
    """Plot mean +/- std total RMS across random seeds."""
    fig, ax = plt.subplots(figsize=(9, 5.4), dpi=160)
    fig.patch.set_facecolor("#f8fafc")
    ax.set_facecolor("#fbfdff")

    for label, seed_curves, color, linestyle in curves:
        if not seed_curves:
            continue

        episodes = np.array([point[0] for point in seed_curves[0]], dtype=np.float64)
        values = np.array(
            [[point[1] for point in curve] for curve in seed_curves],
            dtype=np.float64,
        )
        means = values.mean(axis=0)
        stds = values.std(axis=0)
        smooth_means = np.array(rolling_average(means.tolist(), smooth_window))
        smooth_stds = np.array(rolling_average(stds.tolist(), smooth_window))

        ax.fill_between(
            episodes,
            smooth_means - smooth_stds,
            smooth_means + smooth_stds,
            color=color,
            alpha=0.14,
            linewidth=0,
        )
        ax.plot(
            episodes,
            smooth_means,
            label=label,
            color=color,
            linestyle=linestyle,
            linewidth=2.0,
        )

    ax.set_title(title)
    ax.set_xlabel("Episode")
    ax.set_ylabel("Update-weighted RMS error to true value")
    ax.grid(True, color="#dbe3ec", linewidth=0.8, alpha=0.55)
    ax.legend(
        loc="upper right",
        handlelength=3.8,
        frameon=True,
        framealpha=0.92,
        facecolor="white",
        edgecolor="#d1d5db",
    )
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#64748b")
    ax.spines["bottom"].set_color("#64748b")
    fig.tight_layout()
    fig.savefig(png_path)
    fig.savefig(svg_path)
    plt.close(fig)


def plot_multiseed_subgroup_curves(
    curves: Sequence[Tuple[str, Sequence[Sequence[DiagnosticPoint]], str, str]],
    png_path: Path,
    svg_path: Path,
    smooth_window: int = 9,
) -> None:
    """Plot mean +/- std subgroup RMS curves across random seeds.

    This is the multi-seed version of ``plot_subgroup_curves``.  Each panel
    shows the mean curve across seeds with a shaded one-standard-deviation band.
    """
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), dpi=160, sharex=True)
    fig.patch.set_facecolor("#f8fafc")

    panels = [
        ("All-A states", 2),
        ("D-containing states", 3),
    ]
    for ax, (title, value_index) in zip(axes, panels):
        ax.set_facecolor("#fbfdff")
        for label, seed_curves, color, linestyle in curves:
            if not seed_curves:
                continue

            episodes = np.array(
                [point[0] for point in seed_curves[0]], dtype=np.float64
            )
            values = np.array(
                [[point[value_index] for point in curve] for curve in seed_curves],
                dtype=np.float64,
            )
            means = values.mean(axis=0)
            stds = values.std(axis=0)
            smooth_means = np.array(rolling_average(means.tolist(), smooth_window))
            smooth_stds = np.array(rolling_average(stds.tolist(), smooth_window))

            ax.fill_between(
                episodes,
                smooth_means - smooth_stds,
                smooth_means + smooth_stds,
                color=color,
                alpha=0.14,
                linewidth=0,
            )
            ax.plot(
                episodes,
                smooth_means,
                label=label,
                color=color,
                linestyle=linestyle,
                linewidth=1.8,
            )

        ax.set_title(title)
        ax.set_xlabel("Episode")
        ax.grid(True, color="#dbe3ec", linewidth=0.8, alpha=0.55)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_color("#64748b")
        ax.spines["bottom"].set_color("#64748b")

    axes[0].set_ylabel("Update-weighted RMS error to true value")
    axes[1].legend(
        loc="upper right",
        handlelength=3.8,
        frameon=True,
        framealpha=0.92,
        facecolor="white",
        edgecolor="#d1d5db",
    )
    fig.tight_layout()
    fig.savefig(png_path)
    fig.savefig(svg_path)
    plt.close(fig)


def save_true_values(
    path: Path,
    fixed_truth: Dict[State, float],
    early_truth: Dict[State, float],
) -> None:
    """Save analytic true values for every state in each setting."""
    states = sorted(set(fixed_truth) | set(early_truth), key=lambda s: (len(s), s))
    with path.open("w", encoding="utf-8") as handle:
        handle.write("state,fixed_length_true_value,early_termination_true_value\n")
        for state in states:
            fixed = fixed_truth.get(state, "")
            early = early_truth.get(state, "")
            fixed_text = "" if fixed == "" else f"{fixed:.8f}"
            early_text = "" if early == "" else f"{early:.8f}"
            handle.write(f"{state},{fixed_text},{early_text}\n")


def save_probe_values(
    path: Path,
    probe: State,
    trained: Dict[Tuple[str, str], ValueLearner],
    truths: Dict[str, Dict[State, float]],
) -> None:
    """Save true and learned values for one human-readable probe state."""
    learner_order = ("tabular", "linear_prefix", "neural_prefix")
    with path.open("w", encoding="utf-8") as handle:
        handle.write("mode,learner,state,true_value,learned_value\n")
        for mode in ("fixed_length", "early_termination"):
            if probe not in truths[mode]:
                continue
            for learner_name in learner_order:
                if (mode, learner_name) not in trained:
                    continue
                learner = trained[(mode, learner_name)]
                handle.write(
                    f"{mode},{learner_name},{probe},"
                    f"{truths[mode][probe]:.8f},{learner.predict(probe):.8f}\n"
                )
