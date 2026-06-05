# Angel/Demon Fixed-Policy Value Learning Experiment

This document describes the current toy experiment. The goal is to test whether
a value function can learn prefix-level values from trajectory-level terminal
feedback under a fixed policy.

The experiment does not include actor learning, TD learning, PPO, or GRPO. It
only studies critic/value learning.

## 1. Core Question

The motivating question is:

```text
Under sparse trajectory-level reward, can a prefix-level value function learn
accurate values?
```

This is meant as a small analogue of LLM RL settings where:

```text
prefix = prompt + partial completion
terminal reward = outcome reward for the full completion
critic = value model predicting expected final reward from the prefix
```

The current experiment keeps the policy fixed so that we can isolate the value
learning problem.

## 2. Environment Abstraction

The environment is a history-state abstraction of a gridworld with two tile
types:

```text
A = Angel
D = Demon
```

Instead of modeling 2D coordinates, the experiment models the sequence of tile
types encountered along a trajectory.

For example, possible history states are:

```text
""
"A"
"AA"
"AAAD"
"AADADA"
```

The empty string `""` is the initial state before any tile has been observed.

This abstraction keeps the key difficulty:

```text
The state is the full history, so the number of possible states grows
exponentially with trajectory length T.
```

## 3. Fixed Policy

The data-generating policy is fixed:

```text
P(A) = 1 - p_D
P(D) = p_D
```

The default setting is:

```text
T = 8
p_D = 0.2
P(A) = 0.8
```

There is no actor optimization in the current experiment.

## 4. Reward

Reward is only given at the end of a trajectory:

```text
R = +1  if the trajectory contains only A
R = -1  if the trajectory contains at least one D
```

Therefore any state that already contains `D` has true value `-1`.

For example:

```text
V*(AAAD) = -1
```

because after seeing a Demon, the final trajectory reward is guaranteed to be
`-1`.

## 5. Two Termination Settings

The experiment compares two environment settings.

### 5.1 Fixed-Length Setting

In the fixed-length setting, every trajectory lasts exactly `T` steps.

Even if the agent observes a Demon early, the trajectory continues until length
`T`.

Example:

```text
A A D A A A D A
```

This trajectory has reward:

```text
R = -1
```

because it contains at least one `D`.

For default `T = 8`, the number of possible history states is:

```text
1 + 2 + 4 + ... + 2^8 = 2^9 - 1 = 511
```

### 5.2 Early-Termination Setting

In the early-termination setting, the trajectory stops immediately when `D` is
observed.

Example:

```text
A A D
```

The trajectory terminates at `D` and receives:

```text
R = -1
```

If all `T` tiles are Angel, then the trajectory receives:

```text
R = +1
```

For default `T = 8`, the reachable states are only:

```text
""

"A", "AA", "AAA", ..., "AAAAAAAA"

"D", "AD", "AAD", "AAAD", ..., "AAAAAAAD"
```

So the number of reachable states is:

```text
1 + 2T = 17
```

This is much smaller than the fixed-length state space.

## 6. True Value

The true value is computed analytically.

For any state containing `D`:

```text
V*(s) = -1
```

For an all-A prefix of length `t`:

```text
s = A^t
```

the true value is:

```text
V*(s) = 2 * (1 - p_D)^(T - t) - 1
```

Reason:

```text
future success probability = (1 - p_D)^(T - t)

V*(s)
= P(success) * (+1) + P(failure) * (-1)
= P(success) - (1 - P(success))
= 2 * P(success) - 1
```

With the default `p_D = 0.2` and `T = 8`:

```text
V*(A^t) = 2 * 0.8^(8 - t) - 1
```

## 7. Learning Signal

The value learner receives trajectory-level feedback.

After sampling a full trajectory, every prefix in that trajectory is trained
toward the same final return `G`.

Example trajectory:

```text
"", "A", "AA", "AAD", "AADA", ..., "AADAAAA"
```

Final reward:

```text
G = -1
```

Then every prefix above is updated toward `-1`.

The tabular update is:

```text
V(s) <- V(s) + alpha * (G - V(s))
```

The function approximation update is:

```text
V_hat(s) = w · phi(s)

w <- w + alpha * (G - V_hat(s)) * phi(s)
```

This is Monte Carlo return regression, not TD learning.

## 8. Value Learners

The experiment compares three critic classes.

### 8.1 Tabular Critic

The tabular critic stores one scalar value per exact history string:

```text
V["A"]
V["AA"]
V["AAAD"]
V["AADADA"]
```

Different states do not share parameters.

This can work well when a state is visited many times, but it does not scale to
large `T` because the state space is exponential.

### 8.2 Linear Prefix Critic

The linear-prefix critic uses a linear function:

```text
V_hat(s) = w · phi(s)
```

The feature vector contains:

```text
1. bias
2. len(s) / T
3. one indicator per position for A
4. one indicator per position for D
```

For default `T = 8`, the feature dimension is:

```text
2 * T + 2 = 18
```

The model is intentionally not given the perfect feature:

```text
has_demon = whether the prefix contains D
```

This makes the function approximation problem less hand-engineered and closer
to the question of whether a critic can learn useful prefix values from raw
prefix structure.

### 8.3 Neural Prefix Critic

The neural-prefix critic uses the same feature vector as the linear model, but
passes it through a small one-hidden-layer MLP:

```text
h = tanh(W1 phi(s) + b1)
V_hat(s) = W2 h + b2
```

It is still trained with the same Monte Carlo final-return target.  The point
is to test whether a slightly stronger nonlinear function class can learn rules
such as "any D in the prefix implies failure" without receiving a hand-coded
`has_demon` feature.

## 9. Evaluation Metric

The main y-axis in the plot is:

```text
Update-weighted RMS error to true value
```

The formula is:

```text
RMS = sqrt( sum_s w(s) * (V_hat(s) - V*(s))^2 / sum_s w(s) )
```

where:

```text
V*(s) = analytic true value
V_hat(s) = learned critic prediction
w(s) = expected number of updates to state s per sampled episode
```

So this is an on-policy state-update-weighted error, not a uniform average over
all strings.  The denominator `sum_s w(s)` is the expected total number of
state updates per episode.

### 9.1 RMS States in Fixed-Length Setting

For `fixed_length`, the RMS is computed over all histories of length `0` through
`T`.

Default number of states:

```text
511
```

The state weight is:

```text
w(s) = p_D^(number of D in s) * (1 - p_D)^(number of A in s)
```

Example:

```text
w("AAAD") = 0.8^3 * 0.2
```

### 9.2 RMS States in Early-Termination Setting

For `early_termination`, the RMS is computed only over states reachable under
early stopping:

```text
""
"A", "AA", ..., "A" * T
"D", "AD", ..., "A" * (T - 1) + "D"
```

Default number of states:

```text
17
```

The weights are:

```text
w("A" * t) = 0.8^t

w("A" * (t - 1) + "D") = 0.8^(t - 1) * 0.2
```

## 10. Plot

The plot contains six curves:

```text
fixed_length / tabular
fixed_length / linear_prefix
fixed_length / neural_prefix
early_termination / tabular
early_termination / linear_prefix
early_termination / neural_prefix
```

Current visual encoding:

```text
each curve has a distinct color
tabular = solid line
linear_prefix = dashed line
neural_prefix = dash-dot line
```

The plot shows:

```text
line = mean across random seeds
shaded band = one standard deviation across random seeds
```

The default smoothing window is:

```text
smooth_window = 9
```

CSV files always store the raw unsmoothed data.

The default number of random seeds for figures is:

```text
num_seeds = 5
```

Set `--num-seeds 1` to generate single-seed figures.

## 11. Default Hyperparameters

The current defaults are:

```text
horizon T = 8
demon_prob p_D = 0.2
episodes = 20000
eval_every = 100
tabular alpha = 0.05
linear alpha = 0.01
neural alpha = 0.005
neural hidden dim = 32
validation_episodes = 1024
smooth_window = 9
seed = 7
```

## 12. Current Observation

Under the default setting, the probe state is:

```text
AAAD
```

Its true value is:

```text
V*(AAAD) = -1
```

A typical run gives:

```text
fixed_length / tabular       learned V(AAAD) ≈ -1.000
fixed_length / linear_prefix learned V(AAAD) ≈ -1.036
fixed_length / neural_prefix learned V(AAAD) ≈ -1.029
early_stop / tabular         learned V(AAAD) ≈ -1.000
early_stop / linear_prefix   learned V(AAAD) ≈ -0.455
early_stop / neural_prefix   learned V(AAAD) ≈ -0.779
```

The main takeaway is:

```text
Tabular value learning can do reasonably well from trajectory-level feedback
in this small setting.

The simple linear function approximator is noticeably worse, especially for the
fixed-length trajectory-level setting.

The neural function approximator improves strongly over the linear one.  This
means the experiment should not be read as "trajectory-level feedback always
makes value learning worse"; the difficulty depends heavily on the value
function class and on the update-weighted state distribution used for RMS.
```

More carefully:

```text
Trajectory-level terminal reward is not necessarily insufficient by itself.
The problem appears when the prefix-level critic must generalize with an
imperfect function approximator.
```

This is the toy analogue of the concern that, in LLM-style outcome-reward RL,
the actor may receive useful trajectory-level feedback while the critic/value
model struggles to learn accurate prefix-level values.

## 13. Run Command

Default run:

```powershell
python value_experiment.py --horizon 8 --demon-prob 0.2 --episodes 20000
```

Disable smoothing:

```powershell
python value_experiment.py --smooth-window 1
```

Increase trajectory length:

```powershell
python value_experiment.py --horizon 16 --demon-prob 0.2 --episodes 50000
```

Outputs are saved under:

```text
outputs/
```

Important files:

```text
outputs/learning_curves.png
outputs/learning_curves.svg
outputs/probe_values.csv
outputs/true_values.csv
outputs/multiseed_total_rms.csv
outputs/fixed_length_tabular_curve.csv
outputs/fixed_length_linear_prefix_curve.csv
outputs/fixed_length_neural_prefix_curve.csv
outputs/early_termination_tabular_curve.csv
outputs/early_termination_linear_prefix_curve.csv
outputs/early_termination_neural_prefix_curve.csv
```
