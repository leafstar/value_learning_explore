import unittest

from angel_demon.environment import all_histories
from angel_demon.true_value import (
    analytic_values,
    state_distribution_early,
    state_distribution_fixed,
    true_value_early_termination,
    true_value_fixed_length,
)


class TrueValueTests(unittest.TestCase):
    def test_d_containing_states_have_value_minus_one(self) -> None:
        self.assertEqual(true_value_fixed_length("AAAD", 8, 0.2), -1.0)
        self.assertEqual(true_value_early_termination("AAAD", 8, 0.2), -1.0)

    def test_all_a_prefix_formula(self) -> None:
        self.assertAlmostEqual(true_value_fixed_length("", 2, 0.2), 2 * 0.8**2 - 1)
        self.assertAlmostEqual(true_value_fixed_length("A", 2, 0.2), 2 * 0.8 - 1)
        self.assertEqual(true_value_fixed_length("AA", 2, 0.2), 1.0)

    def test_analytic_value_tables_for_horizon_2(self) -> None:
        states = all_histories(2)
        fixed, early = analytic_values(states, horizon=2, demon_prob=0.2)

        self.assertEqual(len(fixed), 7)
        self.assertEqual(len(early), 5)
        self.assertIn("DA", fixed)
        self.assertNotIn("DA", early)
        self.assertEqual(early["AD"], -1.0)

    def test_fixed_state_distribution_for_horizon_2(self) -> None:
        weights = state_distribution_fixed(horizon=2, demon_prob=0.2)

        self.assertEqual(weights[""], 1.0)
        self.assertAlmostEqual(weights["A"], 0.8)
        self.assertAlmostEqual(weights["D"], 0.2)
        self.assertAlmostEqual(weights["AA"], 0.64)
        self.assertAlmostEqual(weights["AD"], 0.16)
        self.assertAlmostEqual(weights["DA"], 0.16)
        self.assertAlmostEqual(weights["DD"], 0.04)

    def test_early_state_distribution_for_horizon_2(self) -> None:
        weights = state_distribution_early(horizon=2, demon_prob=0.2)

        self.assertEqual(set(weights), {"", "A", "AA", "D", "AD"})
        self.assertEqual(weights[""], 1.0)
        self.assertAlmostEqual(weights["A"], 0.8)
        self.assertAlmostEqual(weights["AA"], 0.64)
        self.assertAlmostEqual(weights["D"], 0.2)
        self.assertAlmostEqual(weights["AD"], 0.16)

    def test_edge_case_demon_prob_zero(self) -> None:
        self.assertEqual(true_value_fixed_length("", 3, 0.0), 1.0)
        self.assertEqual(true_value_early_termination("AAA", 3, 0.0), 1.0)

    def test_edge_case_demon_prob_one(self) -> None:
        self.assertEqual(true_value_fixed_length("", 3, 1.0), -1.0)
        self.assertEqual(true_value_fixed_length("A", 3, 1.0), -1.0)
        self.assertEqual(true_value_fixed_length("D", 3, 1.0), -1.0)


if __name__ == "__main__":
    unittest.main()
