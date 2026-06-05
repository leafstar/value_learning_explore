import math
import unittest

from angel_demon.metrics import explained_variance, rms_error, subgroup_rms_errors


class MetricsTests(unittest.TestCase):
    def test_weighted_rms_error(self) -> None:
        truth = {"A": 1.0, "D": -1.0}
        weights = {"A": 0.75, "D": 0.25}

        def predict(state: str) -> float:
            return {"A": 0.0, "D": -1.0}[state]

        self.assertAlmostEqual(rms_error(predict, truth, weights), math.sqrt(0.75))

    def test_subgroup_rms_errors(self) -> None:
        truth = {"": 0.0, "A": 1.0, "D": -1.0, "AD": -1.0}
        weights = {"": 1.0, "A": 0.8, "D": 0.2, "AD": 0.16}

        def predict(state: str) -> float:
            return 0.0

        all_a_rms, d_rms = subgroup_rms_errors(predict, truth, weights)

        self.assertAlmostEqual(all_a_rms, math.sqrt(0.8 / 1.8))
        self.assertEqual(d_rms, 1.0)

    def test_explained_variance_perfect_predictions(self) -> None:
        samples = [("A", 1), ("D", -1), ("AA", 1), ("AD", -1)]

        def predict(state: str) -> float:
            return 1.0 if state in {"A", "AA"} else -1.0

        self.assertAlmostEqual(explained_variance(predict, samples), 1.0)

    def test_explained_variance_constant_targets(self) -> None:
        samples = [("D", -1), ("AD", -1)]

        def predict(_: str) -> float:
            return -1.0

        self.assertEqual(explained_variance(predict, samples), 0.0)


if __name__ == "__main__":
    unittest.main()
