import unittest

from angel_demon.reporting import rolling_average


class ReportingTests(unittest.TestCase):
    def test_rolling_average_window_one_is_identity(self) -> None:
        self.assertEqual(rolling_average([1, 2, 3], 1), [1.0, 2.0, 3.0])

    def test_centered_rolling_average(self) -> None:
        self.assertEqual(
            rolling_average([1, 2, 3, 4, 5], 3),
            [1.5, 2.0, 3.0, 4.0, 4.5],
        )


if __name__ == "__main__":
    unittest.main()
