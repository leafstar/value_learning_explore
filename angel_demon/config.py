"""Default experiment configuration.

Most experiments can be run by changing only these values or overriding them
from the command line.  The defaults are intentionally small enough to run
quickly while still showing the difference between fixed-length trajectory-level
feedback and early termination.
"""

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Config:
    """Hyperparameters and output settings for one experiment run."""

    # Maximum number of generated tiles/tokens in one trajectory.
    horizon: int = 8

    # Fixed-policy probability of sampling a Demon tile at each step.
    demon_prob: float = 0.2

    # Number of sampled trajectories used to train each value learner.
    episodes: int = 20_000

    # Record metrics every N episodes.
    eval_every: int = 100

    # Learning rate for the tabular Monte Carlo value learner.
    alpha: float = 0.05

    # Learning rate for the linear-prefix Monte Carlo value learner.
    linear_alpha: float = 0.01

    # Learning rate for the neural-prefix Monte Carlo value learner.
    neural_alpha: float = 0.005

    # Hidden units in the small one-hidden-layer neural value learner.
    neural_hidden_dim: int = 32

    # Number of held-out sampled trajectories for explained variance.
    # This does not affect the RMS-to-true-value metric.
    validation_episodes: int = 1_024

    # Rolling-average window used only for plotting.  CSV files remain raw.
    smooth_window: int = 9

    # Number of random seeds for the mean +/- std diagnostic plot.
    # Set to 1 to skip meaningful uncertainty bands while preserving output.
    num_seeds: int = 5

    # Base seed.  Each environment mode derives a deterministic offset from it.
    seed: int = 7

    # Directory for CSV files and figures.
    outdir: Path = Path("outputs")
