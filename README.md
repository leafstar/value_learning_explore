# History-State Angel/Demon Value Learning

This experiment compares two closely related value-learning settings for a
history-state gridworld. Each state is the complete sequence of observed tile
types, for example `A`, `AAD`, or `AAAD`.

## Environment

- Each step reveals an Angel tile `A` with probability `1 - p_D`.
- Each step reveals a Demon tile `D` with probability `p_D`.
- The maximum trajectory length is `T`.
- The learned value function is a critic over the prefix/history state.

The script compares two reward/termination rules:

1. **Fixed-length terminal reward**: the trajectory always lasts exactly `T`
   steps. If any Demon appears anywhere in the trajectory, the final reward is
   `-1`; otherwise the final reward is `1`.
2. **Early termination on Demon**: the trajectory ends immediately when a Demon
   is observed and receives reward `-1`. If all `T` tiles are Angel, the final
   reward is `1`.

In both settings, any state containing a Demon has true value `-1`. For example,
`V(AAAD) = -1`. The important difference is the visited state space: fixed-length
episodes can visit all `2^(T+1)-1` histories, while early termination can only
visit all-A prefixes and one-D terminal histories, which is linear in `T`.

For all-A prefixes, the analytic true value is:

```text
V(A...A) = 2 * (1 - p_D)^(T - len(state)) - 1
```

For histories containing `D`, the true value is:

```text
V(history with D) = -1
```

## Run

```powershell
python value_experiment.py --horizon 8 --demon-prob 0.2 --episodes 20000
```

The old command still works because `experiment.py` is kept as a compatibility
wrapper.

Use `--smooth-window` to control rolling-average smoothing in the plot:

```powershell
python value_experiment.py --smooth-window 1
```

`1` disables smoothing. The CSV files always contain the raw unsmoothed data.

All figures are generated from multiple random seeds by default:

```powershell
python value_experiment.py --num-seeds 5
```

The plotted line is the mean across seeds and the shaded band is one standard
deviation. Set `--num-seeds 1` if you want single-seed figures.

## Tests

Run the unit tests with:

```powershell
python -m unittest discover -v
```

The tests cover environment samplers, analytic true values, update-weighted RMS
metrics, value learners, training-loop output shape, and the plot smoothing
helper.

## Code Structure

- `value_experiment.py`: command-line entrypoint that wires this archived value
  experiment together.
- `experiment.py`: compatibility wrapper that forwards to `value_experiment.py`.
- `angel_demon/environment.py`: trajectory sampling and environment modes.
- `angel_demon/true_value.py`: analytic true values and state distributions.
- `angel_demon/learners.py`: tabular, linear-prefix, and neural-prefix value
  learners.
- `angel_demon/training.py`: fixed-policy Monte Carlo training loop.
- `angel_demon/metrics.py`: RMS true-value error and explained variance.
- `angel_demon/reporting.py`: CSV writers and matplotlib plotting.

Outputs are written to `outputs/`:

- `true_values.csv`: analytic true values for every history in each setting.
- `fixed_length_tabular_curve.csv`: tabular critic curve for fixed-length episodes.
- `fixed_length_linear_prefix_curve.csv`: linear prefix critic curve for fixed-length episodes.
- `fixed_length_neural_prefix_curve.csv`: neural prefix critic curve for fixed-length episodes.
- `early_termination_tabular_curve.csv`: tabular critic curve for early termination.
- `early_termination_linear_prefix_curve.csv`: linear prefix critic curve for early termination.
- `early_termination_neural_prefix_curve.csv`: neural prefix critic curve for early termination.
- `probe_values.csv`: true and learned values for the probe state `AAAD`.
- `learning_curves.png`: total RMS mean +/- std across random seeds.
- `learning_curves.svg`: SVG copy of the same matplotlib plot.
- `*_diagnostic_curve.csv`: raw total/all-A/D-containing RMS diagnostics.
- `subgroup_rms_curves.png`: all-A vs D-containing RMS mean +/- std across seeds.
- `multiseed_total_rms.csv`: total RMS mean and std across random seeds.

The default learning rule is constant-step-size Monte Carlo return regression:

```text
V(s) <- V(s) + alpha * (G - V(s))
```

where `G` is the final return of the sampled episode.

The script compares three fixed-policy critic classes:

- `tabular`: one scalar value per exact history string.
- `linear_prefix`: a linear function of raw prefix-position indicators and length.
- `neural_prefix`: a small one-hidden-layer neural network over the same prefix
  features.

The RMS metric is weighted by expected state-update counts.  For example, in
early termination, state `A` has raw expected update count `P(first tile is A)`,
but its aggregate RMS weight is this count divided by the expected total number
of state updates per episode.

No policy optimization, TD bootstrapping, PPO, or GRPO is used here.

Additional diagnostics split RMS into all-A and D-containing state groups. This
helps diagnose why early termination can have noisier curves: early-stop
evaluation puts much more weight on all-A prefixes, whose Monte Carlo returns
still contain future randomness.
