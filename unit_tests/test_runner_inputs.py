import unittest
from unittest.mock import patch

import numpy as np
import torch

from physmani_bench import runner


class RunnerInputTest(unittest.TestCase):

    def test_initial_point_cloud_sampling(self):
        state = torch.random.get_rng_state()
        try:
            for count in (4, 30001):
                with self.subTest(count=count):
                    xyz = torch.tensor([1., 2., 3.], dtype=torch.float64)
                    pcd = xyz.reshape(1, 1, 3, 1, 1).repeat(
                        1, 1, 1, 1, count
                    )
                    result = runner.update_actioner_kwargs_init_frames(
                        None, pcd, None, 2, 10, True
                    )
                    self.assertEqual(set(result), {"velmap_pc"})
                    points = result["velmap_pc"]
                    self.assertEqual(tuple(points.shape), (1, 30000, 9))
                    self.assertEqual(points.dtype, pcd.dtype)
                    torch.testing.assert_close(
                        points[0, :, :3], xyz.expand(30000, 3)
                    )
                    self.assertEqual(
                        torch.count_nonzero(points[..., 3:]).item(), 0
                    )
        finally:
            torch.random.set_rng_state(state)

    def test_subsequent_frames_preserve_order(self):
        frames = [torch.full((4, 9), value) for value in (2., 7.)]
        result = runner.update_actioner_kwargs_subsequent_frames(
            {"velmappc_list": frames}, None, 10, 0.05, 2, True
        )
        self.assertEqual(set(result), {"velmap_pc"})
        self.assertEqual(tuple(result["velmap_pc"].shape), (2, 4, 9))
        torch.testing.assert_close(result["velmap_pc"][0], frames[0])
        torch.testing.assert_close(result["velmap_pc"][1], frames[1])

    def test_unsupported_modes_still_raise(self):
        with self.assertRaises(NotImplementedError):
            runner.update_actioner_kwargs_init_frames(
                None, None, None, 2, 10, False
            )
        with self.assertRaises(NotImplementedError):
            runner.update_actioner_kwargs_subsequent_frames(
                {}, None, 10, 0.05, 2, False
            )

    def test_future_observation_time_selection(self):
        output = {
            "target_time_list": [0.5, 1.0, 1.5],
            "image_list": [
                [torch.full((1, 1, 3, 2, 2), value)]
                for value in (0., 0.25, 1.)
            ],
            "depth_list": [
                [torch.full((1, 1, 2, 2), value)]
                for value in (1., 2., 3.)
            ],
            "eepose_list": [
                torch.full((7,), value) for value in (1., 2., 3.)
            ],
            "openness_list": [
                torch.tensor([value]) for value in (0., 1., 0.)
            ],
        }

        def fake_pcd(depth_m, view_dict):
            return np.repeat(depth_m[..., None], 3, axis=-1)

        with patch.object(
            runner, "convert_depth_to_pcd", side_effect=fake_pcd
        ) as convert:
            rgb, pcd, mask, gripper = runner.select_next_obs(
                output, [{}], 0.5, 10, 0.05, 2
            )
            self.assertEqual(tuple(rgb.shape), (2, 1, 3, 2, 2))
            torch.testing.assert_close(
                rgb[0], torch.full((1, 3, 2, 2), -0.5)
            )
            torch.testing.assert_close(rgb[1], torch.ones(1, 3, 2, 2))
            self.assertEqual(tuple(pcd.shape), (2, 1, 3, 2, 2))
            torch.testing.assert_close(
                pcd[0], torch.full((1, 3, 2, 2), 2.)
            )
            torch.testing.assert_close(
                pcd[1], torch.full((1, 3, 2, 2), 3.)
            )
            self.assertIsNone(mask)
            torch.testing.assert_close(
                gripper,
                torch.tensor([[2.] * 7 + [1.], [3.] * 7 + [0.]]),
            )
            self.assertEqual(convert.call_count, 2)
            with self.assertRaisesRegex(
                AssertionError, "cannot find suitable next obs"
            ):
                runner.select_next_obs(output, [{}], 0.51, 10, 0.05, 2)
            self.assertEqual(convert.call_count, 2)


if __name__ == "__main__":
    unittest.main()