import unittest
from unittest.mock import patch

import numpy as np

from physmani_bench import env


class PointCloudUtilityTest(unittest.TestCase):
    def test_geometry_cache_and_input_contracts(self):
        depth = np.array([[1., 2.], [3., 4.]], dtype=np.float64)
        intrinsics = np.array([
            [2., 0., 0.5],
            [0., 4., 0.25],
            [0., 0., 1.],
        ])
        extrinsics = np.array([
            [0., -1., 0., 1.],
            [1., 0., 0., 2.],
            [0., 0., 1., 3.],
            [0., 0., 0., 1.],
        ])
        expected = np.array([
            [[1.0625, 1.75, 4.], [1.125, 2.5, 5.]],
            [[0.4375, 1.25, 6.], [0.25, 3., 7.]],
        ], dtype=np.float32)
        originals = [a.copy() for a in (depth, intrinsics, extrinsics)]
        convert = env.pointcloud_from_depth_and_camera_params_inplace

        with patch.dict(env._UV_CACHE, {}, clear=True):
            result = convert(depth, extrinsics, intrinsics)
            self.assertEqual(result.shape, (2, 2, 3))
            self.assertEqual(result.dtype, np.dtype("float32"))
            np.testing.assert_allclose(result, expected)
            self.assertEqual(len(env._UV_CACHE), 1)
            cached_grid = next(iter(env._UV_CACHE.values()))

            result = convert(depth * 2, extrinsics, intrinsics)
            translation = extrinsics[:3, 3]
            expected_twice = (expected - translation) * 2 + translation
            np.testing.assert_allclose(result, expected_twice)
            self.assertEqual(len(env._UV_CACHE), 1)
            self.assertIs(next(iter(env._UV_CACHE.values())), cached_grid)

            with self.assertRaises(AssertionError):
                convert(np.zeros((2, 2, 1)), extrinsics, intrinsics)
            with self.assertRaises(ValueError):
                convert(depth, extrinsics, np.eye(2))

        for current, original in zip(
            (depth, intrinsics, extrinsics), originals
        ):
            np.testing.assert_array_equal(current, original)


if __name__ == "__main__":
    unittest.main()