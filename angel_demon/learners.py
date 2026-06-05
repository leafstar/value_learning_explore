"""Value-function learners used in the fixed-policy experiment.

All learners receive the same Monte Carlo supervision:

    every prefix in a sampled trajectory is trained toward the final return G.

There is no TD bootstrap here.  This is intentionally close to outcome-reward
critic training, where the model sees a partial prefix and is asked to predict
the final completion reward.
"""

from collections import defaultdict
from typing import Dict, Sequence

import numpy as np

from .types import State, Trajectory


class ValueLearner:
    """Small interface shared by all value learners."""

    def update(self, trajectory: Trajectory, reward: int) -> None:
        """Update the learner from one sampled trajectory and final reward."""
        raise NotImplementedError

    def predict(self, state: State) -> float:
        """Predict V(state)."""
        raise NotImplementedError

    def predict_many(self, states: Sequence[State]) -> np.ndarray:
        """Predict V(state) for a sequence of states.

        Subclasses with vectorized implementations override this.  The default
        loop keeps the interface simple for tabular learners and tests.
        """
        return np.array([self.predict(state) for state in states], dtype=np.float64)


class TabularMCLearner(ValueLearner):
    """Monte Carlo learner with one independent scalar per exact history."""

    def __init__(self, alpha: float):
        self.alpha = alpha
        self.values: Dict[State, float] = defaultdict(float)

    def update(self, trajectory: Trajectory, reward: int) -> None:
        """Move every visited prefix toward the final trajectory reward."""
        for state in trajectory:
            self.values[state] += self.alpha * (reward - self.values[state])

    def predict(self, state: State) -> float:
        return self.values[state]


class LinearPrefixMCLearner(ValueLearner):
    """Linear critic over raw prefix positions.

    The model is intentionally simple:

        V_hat(s) = w dot phi(s)

    It receives position-level A/D indicators and normalized prefix length, but
    it does not receive the hand-engineered perfect feature ``has_demon``.  This
    makes the function-approximation task nontrivial: the learner must discover
    from shared linear weights that any D in the prefix implies value -1.
    """

    def __init__(self, horizon: int, alpha: float):
        self.horizon = horizon
        self.alpha = alpha
        self.weights = np.zeros(2 * horizon + 2, dtype=np.float64)
        self._feature_cache: Dict[State, np.ndarray] = {}

    def update(self, trajectory: Trajectory, reward: int) -> None:
        """Run one stochastic-gradient pass over all prefixes in a trajectory."""
        for state in trajectory:
            phi = self._features(state)
            prediction = float(self.weights @ phi)
            self.weights += self.alpha * (reward - prediction) * phi

    def predict(self, state: State) -> float:
        return float(self.weights @ self._features(state))

    def predict_many(self, states: Sequence[State]) -> np.ndarray:
        if not states:
            return np.array([], dtype=np.float64)
        features = np.vstack([self._features(state) for state in states])
        return features @ self.weights

    def _features(self, state: State) -> np.ndarray:
        """Return cached prefix features for this learner's horizon."""
        if state not in self._feature_cache:
            self._feature_cache[state] = prefix_features(state, self.horizon)
        return self._feature_cache[state]


class NeuralPrefixMCLearner(ValueLearner):
    """Small one-hidden-layer neural critic over prefix features.

    This learner keeps the same Monte Carlo target as the tabular and linear
    learners, but it has a nonlinear hidden layer:

        h = tanh(W1 phi(s) + b1)
        V_hat(s) = W2 h + b2

    The nonlinear layer can represent simple interactions such as "any D has
    appeared" without giving the model that feature by hand.  It is still tiny
    on purpose, so the experiment remains easy to inspect.
    """

    def __init__(
        self,
        horizon: int,
        alpha: float,
        hidden_dim: int,
        seed: int,
    ):
        self.horizon = horizon
        self.alpha = alpha
        self.hidden_dim = hidden_dim
        self._feature_cache: Dict[State, np.ndarray] = {}

        input_dim = 2 * horizon + 2
        rng = np.random.default_rng(seed)

        # Xavier-style scaling keeps the initial predictions near zero without
        # making the tanh layer immediately saturate.
        input_scale = np.sqrt(2.0 / max(input_dim + hidden_dim, 1))
        output_scale = np.sqrt(2.0 / max(hidden_dim + 1, 1))
        self.w1 = rng.normal(0.0, input_scale, size=(input_dim, hidden_dim))
        self.b1 = np.zeros(hidden_dim, dtype=np.float64)
        self.w2 = rng.normal(0.0, output_scale, size=hidden_dim)
        self.b2 = 0.0

    def update(self, trajectory: Trajectory, reward: int) -> None:
        """Run one vectorized backprop step over all prefixes in a trajectory."""
        features = np.vstack([self._features(state) for state in trajectory])
        hidden = np.tanh(features @ self.w1 + self.b1)
        predictions = hidden @ self.w2 + self.b2
        errors = reward - predictions

        # This is a batch version of the same Monte Carlo regression objective:
        # every prefix in the trajectory contributes one squared-error term
        # toward the final return.
        hidden_grad = errors[:, None] * self.w2[None, :] * (1.0 - hidden**2)
        self.w2 += self.alpha * (hidden.T @ errors)
        self.b2 += self.alpha * float(errors.sum())
        self.w1 += self.alpha * (features.T @ hidden_grad)
        self.b1 += self.alpha * hidden_grad.sum(axis=0)

    def predict(self, state: State) -> float:
        phi = self._features(state)
        hidden = np.tanh(phi @ self.w1 + self.b1)
        return float(hidden @ self.w2 + self.b2)

    def predict_many(self, states: Sequence[State]) -> np.ndarray:
        if not states:
            return np.array([], dtype=np.float64)
        features = np.vstack([self._features(state) for state in states])
        hidden = np.tanh(features @ self.w1 + self.b1)
        return hidden @ self.w2 + self.b2

    def _features(self, state: State) -> np.ndarray:
        """Return cached prefix features for this learner's horizon."""
        if state not in self._feature_cache:
            self._feature_cache[state] = prefix_features(state, self.horizon)
        return self._feature_cache[state]

def prefix_features(state: State, horizon: int) -> np.ndarray:
    """Encode a history string as fixed-size linear features.

    Feature layout for horizon T:

        index 0: bias = 1
        index 1: normalized prefix length len(state) / T
        next T entries: one-hot indicators that position i is A
        next T entries: one-hot indicators that position i is D

    For T=8, the feature dimension is 2*T + 2 = 18.
    """
    features = np.zeros(2 * horizon + 2, dtype=np.float64)
    features[0] = 1.0
    features[1] = len(state) / max(horizon, 1)

    a_offset = 2
    d_offset = 2 + horizon
    for index, tile in enumerate(state):
        if index >= horizon:
            break
        if tile == "A":
            features[a_offset + index] = 1.0
        elif tile == "D":
            features[d_offset + index] = 1.0
    return features
