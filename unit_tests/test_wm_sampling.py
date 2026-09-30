"""Lock sampled indices and random-state consumption before migration."""

import unittest

import numpy as np

from physmani_wm.sampling import sample_points


class WorldModelSamplingTest(unittest.TestCase):
    def setUp(self):
        original_state = np.random.get_state()
        self.addCleanup(np.random.set_state, original_state)

    def test_indices_and_following_random_values_match_baseline(self):
        # Recorded from the original function in both runtime environments.
        cases = (
            (
                3,
                [2, 0, 1],
                [835, 763, 707, 359],
            ),
            (
                5,
                [4, 0, 3, 3, 3],
                [359, 9, 723, 277],
            ),
            (
                8,
                [4, 0, 3, 3, 3, 1, 3, 2],
                [804, 599, 70, 472],
            ),
            (
                0,
                [],
                [835, 763, 707, 359],
            ),
        )

        for target_count, expected_indices, expected_next in cases:
            with self.subTest(target_count=target_count):
                np.random.seed(0)

                indices = sample_points(N=5, target_N=target_count)
                following = np.random.randint(0, 1000, size=4).tolist()

                self.assertIsInstance(indices, list)
                self.assertEqual(indices, expected_indices)
                self.assertEqual(following, expected_next)


if __name__ == "__main__":
    unittest.main(verbosity=2)