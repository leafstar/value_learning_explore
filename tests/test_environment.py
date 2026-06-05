import unittest

import numpy as np

from angel_demon.environment import (
    EARLY_TERMINATION,
    FIXED_LENGTH,
    all_histories,
    is_reachable_early_state,
    mode_seed,
    sample_early_termination_episode,
    sample_fixed_length_episode,
    sampler_for,
    terminal_reward,
)


class EnvironmentTests(unittest.TestCase):
    def test_all_histories_count_and_contents_for_horizon_2(self) -> None:
        histories = all_histories(2)

        self.assertEqual(len(histories), 7)
        self.assertEqual(
            set(histories),
            {"", "A", "D", "AA", "AD", "DA", "DD"},
        )

    def test_terminal_reward(self) -> None:
        self.assertEqual(terminal_reward(""), 1)
        self.assertEqual(terminal_reward("AAAA"), 1)
        self.assertEqual(terminal_reward("AAAD"), -1)
        self.assertEqual(terminal_reward("D"), -1)

    def test_early_reachable_states(self) -> None:
        self.assertTrue(is_reachable_early_state(""))
        self.assertTrue(is_reachable_early_state("AAA"))
        self.assertTrue(is_reachable_early_state("AAAD"))
        self.assertTrue(is_reachable_early_state("D"))

        self.assertFalse(is_reachable_early_state("ADAA"))
        self.assertFalse(is_reachable_early_state("DA"))
        self.assertFalse(is_reachable_early_state("ADD"))

    def test_fixed_length_does_not_stop_on_demon(self) -> None:
        rng = np.random.default_rng(0)
        trajectory, reward = sample_fixed_length_episode(
            rng, horizon=3, demon_prob=1.0
        )

        self.assertEqual(trajectory, ["", "D", "DD", "DDD"])
        self.assertEqual(reward, -1)

    def test_early_termination_stops_on_first_demon(self) -> None:
        rng = np.random.default_rng(0)
        trajectory, reward = sample_early_termination_episode(
            rng, horizon=3, demon_prob=1.0
        )

        self.assertEqual(trajectory, ["", "D"])
        self.assertEqual(reward, -1)

    def test_all_angel_episode_rewards_one_in_both_modes(self) -> None:
        fixed_trajectory, fixed_reward = sample_fixed_length_episode(
            np.random.default_rng(0), horizon=3, demon_prob=0.0
        )
        early_trajectory, early_reward = sample_early_termination_episode(
            np.random.default_rng(0), horizon=3, demon_prob=0.0
        )

        self.assertEqual(fixed_trajectory, ["", "A", "AA", "AAA"])
        self.assertEqual(early_trajectory, ["", "A", "AA", "AAA"])
        self.assertEqual(fixed_reward, 1)
        self.assertEqual(early_reward, 1)

    def test_sampler_for_and_mode_seed(self) -> None:
        self.assertIs(sampler_for(FIXED_LENGTH), sample_fixed_length_episode)
        self.assertIs(sampler_for(EARLY_TERMINATION), sample_early_termination_episode)
        self.assertNotEqual(mode_seed(7, FIXED_LENGTH), mode_seed(7, EARLY_TERMINATION))

        with self.assertRaises(ValueError):
            sampler_for("unknown")


if __name__ == "__main__":
    unittest.main()
