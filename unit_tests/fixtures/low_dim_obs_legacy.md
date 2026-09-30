# Frozen legacy low-dimensional observation fixture

Generated on 2026-09-19 from commit 67c65a4 in physmani_v01_refactor,
using the existing utils.common_utils.save_low_dim_obs under Python 3.8
in the 3d_diffuser_actor environment. This is synthetic data, not a
simulator episode.

File: low_dim_obs_legacy.pkl
SHA256: aa9d7583cca10c3cd7eb109c9784e7e4f5ee76b6251377159527e60797b47207
Size: 1077 bytes

The pickle contains the historical utils.common_utils.LowDimObsDemo and
LowDimObservation class paths. Keep this file unchanged when moving those
classes; regenerating it after migration would remove the compatibility case.

It contains two frames, indexed 0 and 1. All arrays are float32:
- gripper_pose: [frame, 0.25, 0.5, 0, 0, 0, 1]
- gripper_open: float(1 - frame)
- joint_positions: arange(7) + frame
- misc.front_camera_intrinsics: identity matrix of shape (3, 3)
- misc.front_camera_extrinsics: identity matrix of shape (4, 4)
- misc.frame_id: frame
- misc.gripper_joint_positions: [0.01, 0.02] + frame, added by the writer
- _expert_trajectories: empty list

Reading this fixture through the benchmark reader protects old collection
data compatibility. It does not establish compatibility with native
RLBench reset_to_demo or represent full simulator collection coverage.
