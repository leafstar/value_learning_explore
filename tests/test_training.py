import tempfile
import unittest
from pathlib import Path

from angel_demon.config import Config
from angel_demon.environment import FIXED_LENGTH, all_histories
from angel_demon.learners import TabularMCLearner
from angel_demon.training import run_learning
from angel_demon.true_value import analytic_values, state_distribution_fixed


class TrainingTests(unittest.TestCase):
    def test_run_learning_returns_expected_curve_shapes(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            cfg = Config(
                horizon=2,
                demon_prob=0.2,
                episodes=10,
                eval_every=5,
                alpha=0.1,
                validation_episodes=4,
                seed=3,
                outdir=Path(tmpdir),
            )
            states = all_histories(cfg.horizon)
            fixed_truth, _ = analytic_values(states, cfg.horizon, cfg.demon_prob)
            weights = state_distribution_fixed(cfg.horizon, cfg.demon_prob)

            learner, curve, diagnostic_curve = run_learning(
                cfg,
                FIXED_LENGTH,
                TabularMCLearner(cfg.alpha),
                fixed_truth,
                weights,
            )

            self.assertIsInstance(learner, TabularMCLearner)
            self.assertEqual([point[0] for point in curve], [0, 5, 10])
            self.assertEqual([point[0] for point in diagnostic_curve], [0, 5, 10])
            self.assertEqual(len(curve[0]), 4)
            self.assertEqual(len(diagnostic_curve[0]), 6)


if __name__ == "__main__":
    unittest.main()
