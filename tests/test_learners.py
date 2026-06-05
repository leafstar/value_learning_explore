import unittest

import numpy as np

from angel_demon.learners import (
    LinearPrefixMCLearner,
    NeuralPrefixMCLearner,
    TabularMCLearner,
    prefix_features,
)


class LearnerTests(unittest.TestCase):
    def test_tabular_mc_single_update(self) -> None:
        learner = TabularMCLearner(alpha=0.5)
        learner.update(["", "A", "AD"], reward=-1)

        self.assertAlmostEqual(learner.predict(""), -0.5)
        self.assertAlmostEqual(learner.predict("A"), -0.5)
        self.assertAlmostEqual(learner.predict("AD"), -0.5)
        self.assertEqual(learner.predict("unseen"), 0.0)

    def test_tabular_mc_repeated_update_moves_toward_reward(self) -> None:
        learner = TabularMCLearner(alpha=0.5)
        learner.update(["A"], reward=1)
        learner.update(["A"], reward=1)

        self.assertAlmostEqual(learner.predict("A"), 0.75)

    def test_prefix_features_layout(self) -> None:
        features = prefix_features("AD", horizon=3)

        expected = np.zeros(8)
        expected[0] = 1.0
        expected[1] = 2 / 3
        expected[2] = 1.0
        expected[6] = 1.0

        np.testing.assert_allclose(features, expected)

    def test_linear_prefix_update_changes_prediction(self) -> None:
        learner = LinearPrefixMCLearner(horizon=3, alpha=0.1)
        before = learner.predict("AD")
        learner.update(["AD"], reward=-1)
        after = learner.predict("AD")

        self.assertEqual(before, 0.0)
        self.assertLess(after, 0.0)

    def test_neural_prefix_update_changes_prediction(self) -> None:
        learner = NeuralPrefixMCLearner(
            horizon=3,
            alpha=0.01,
            hidden_dim=8,
            seed=11,
        )
        before = learner.predict("AD")
        learner.update(["AD"], reward=-1)
        after = learner.predict("AD")

        self.assertLess(after, before)

    def test_neural_prefix_seed_is_reproducible(self) -> None:
        first = NeuralPrefixMCLearner(horizon=3, alpha=0.01, hidden_dim=8, seed=11)
        second = NeuralPrefixMCLearner(horizon=3, alpha=0.01, hidden_dim=8, seed=11)

        self.assertAlmostEqual(first.predict("AAD"), second.predict("AAD"))


if __name__ == "__main__":
    unittest.main()
