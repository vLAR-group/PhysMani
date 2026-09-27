"""PhysMani benchmark environment helpers."""

import json
import math
from importlib import resources
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from pyrep.const import RenderMode
from pyrep.objects import Dummy, VisionSensor
from pyrep.backend import sim, utils
from pyrep.const import ConfigurationPathAlgorithms as Algos
from pyrep.errors import ConfigurationPathError, IKError
from rlbench.action_modes.action_mode import MoveArmThenGripper
from rlbench.action_modes.arm_action_modes import (
    EndEffectorPoseViaPlanning,
    ObjectType,
    assert_action_shape,
    assert_unit_quaternion,
    calculate_delta_pose,
)
from rlbench.demo import Demo
from rlbench.action_modes.gripper_action_modes import Discrete
from rlbench.backend.exceptions import InvalidActionError
from rlbench.video_utils import CircleCameraMotion
from scipy.spatial.transform import Rotation

from physmani_bench import io_utils

ARM2Joint = {
    (46, 0, 0): -1, # base
    (45, 0, 0): 0,
    (44, 0, 0): 1,
    (43, 0, 0): 2,
    (42, 0, 0): 3,
    (41, 0, 0): 4,
    (40, 0, 0): 5,
    (39, 0, 0): 6,
    (35, 0, 0): 6,
    (31, 0, 0): 7, # left tip
    (34, 0, 0): 8, # right tip
}

Joint2ARM = {v: [] for k, v in ARM2Joint.items()}
for k, v in ARM2Joint.items():
    Joint2ARM[v].append(k)

_UV_CACHE = {}

def get_mask_with_obj_indices_ts(
        obj: torch.Tensor,
        indices: List[List[int]],
    ) -> torch.BoolTensor:
    '''
    Args:
        obj: torch.Tensor (B, N, 3) or (N, 3)
        indices: List[List[int]] (n_indices, 3)
    Return:
        mask: torch.BoolTensor (B, N) or (N)
    '''
    indices_tensor = torch.tensor(indices, dtype=obj.dtype, device=obj.device)  # (n_indices, 3)
    if obj.dim() == 3:  # (B, N, 3)
        obj_exp = obj.unsqueeze(2)  # (B, N, 1, 3)
        indices_exp = indices_tensor.unsqueeze(0).unsqueeze(0)  # (1, 1, n_indices, 3)
        match = (obj_exp == indices_exp).all(dim=-1)  # (B, N, n_indices)
        mask = match.any(dim=-1)  # (B, N)
    elif obj.dim() == 2:  # (N, 3)
        obj_exp = obj.unsqueeze(1)  # (N, 1, 3)
        indices_exp = indices_tensor.unsqueeze(0)  # (1, n_indices, 3)
        match = (obj_exp == indices_exp).all(dim=-1)  # (N, n_indices)
        mask = match.any(dim=-1)  # (N,)
    else:
        raise ValueError(f"obj must be of shape (B, N, 3) or (N, 3), but got {obj.shape}")
    return mask


def update_obs(obs, camera_names, cam_list, cam_mask_list):
    for cam_name in camera_names:
        if not cam_name.isdigit():
            continue
        idx = [itm.get_name() for itm in cam_list].index(cam_name)
        cam_sensor = cam_list[idx]
        cam_sensor.handle_explicitly()
        cam_mask_sensor = cam_mask_list[idx]
        cam_mask_sensor.handle_explicitly()
        rgb = cam_sensor.capture_rgb() * 255
        extrinsics = cam_sensor.get_matrix()
        intrinsics = cam_sensor.get_intrinsic_matrix()
        near = cam_sensor.get_near_clipping_plane()
        far = cam_sensor.get_far_clipping_plane()
        depth = cam_sensor.capture_depth()
        depth_m = near + depth * (far - near)
        point_cloud = pointcloud_from_depth_and_camera_params_inplace(
            depth_m,
            extrinsics,
            intrinsics)
        mask = cam_mask_sensor.capture_rgb()
        setattr(obs, f'cam{cam_name}_point_cloud', point_cloud)
        setattr(obs, f'cam{cam_name}_rgb', rgb)
        setattr(obs, f'cam{cam_name}_depth', depth)
        setattr(obs, f'cam{cam_name}_mask', mask)

    # check
    for cam_name in camera_names:
        if not cam_name.isdigit():
            print(cam_name, 'rgb', getattr(obs, f'{cam_name}_rgb').min(), getattr(obs, f'{cam_name}_rgb').max())
            print(cam_name, 'depth', getattr(obs, f'{cam_name}_depth').min(), getattr(obs, f'{cam_name}_depth').max())
            print(cam_name, 'mask', getattr(obs, f'{cam_name}_mask').min(), getattr(obs, f'{cam_name}_mask').max())
        else:
            print(cam_name, 'rgb', getattr(obs, f'cam{cam_name}_rgb').min(), getattr(obs, f'cam{cam_name}_rgb').max())
            print(cam_name, 'depth', getattr(obs, f'cam{cam_name}_depth').min(), getattr(obs, f'cam{cam_name}_depth').max())
            print(cam_name, 'mask', getattr(obs, f'cam{cam_name}_mask').min(), getattr(obs, f'cam{cam_name}_mask').max())
    return


def init_multiple_cameras(
    cam_name_list: List,
    camera_resolution: Tuple[int, int],
):
    def _gen_pose_list(num_cam):
        assert num_cam < 63
        _cam_placeholder = Dummy('cam_cinematic_placeholder')
        _cam = VisionSensor.create(
            resolution=camera_resolution,
            explicit_handling=True,
            render_mode=RenderMode.OPENGL,
        )
        _cam.set_parent(_cam_placeholder)
        pose = VisionSensor('cam_front').get_pose()
        pose[2] += 0.1
        _cam.set_pose(pose)
        rotate_speed = 0.1
        _cam_motion = CircleCameraMotion(
            _cam,
            Dummy('cam_cinematic_base'),
            rotate_speed,
        )
        pose_list = []
        num_all = 63
        for _ in range(num_all):
            _cam_motion.step()
            _cam_motion.save_pose()
            _cam_motion.restore_pose()
            _pose = _cam.get_pose()
            pose_list.append(_pose)
        inter = num_all // num_cam
        pose_list = pose_list[0:len(pose_list):inter]
        return pose_list[:num_cam]

    cam_list, cam_mask_list = [], []
    max_num_cam = 40
    err_msg = f"Error: the default camera views is 0-{max_num_cam}"
    assert all([itm < max_num_cam for itm in cam_name_list]), err_msg
    pose_list = _gen_pose_list(num_cam=max_num_cam)
    pose_list = [pose_list[idx] for idx in cam_name_list]
    for i in range(len(pose_list)):
        cam_placeholder = Dummy('cam_cinematic_placeholder')
        cam = VisionSensor.create(
            resolution=camera_resolution,
            explicit_handling=True,
            render_mode=RenderMode.OPENGL,
        )
        cam.set_name(f'{cam_name_list[i]}')
        cam.set_pose(pose_list[i])
        cam.set_parent(cam_placeholder)
        cam_list.append(cam)

        cam_placeholder = Dummy('cam_cinematic_placeholder')
        cam_mask = VisionSensor.create(
            resolution=camera_resolution,
            explicit_handling=True,
            render_mode=RenderMode.OPENGL_COLOR_CODED,
        )
        cam_mask.set_pose(pose_list[i])
        cam_mask.set_parent(cam_placeholder)
        cam_mask_list.append(cam_mask)
    return cam_list, cam_mask_list


def task_file_to_task_class(task_file):
    import importlib

    name = task_file.replace(".py", "")
    class_name = "".join([w[0].upper() + w[1:] for w in name.split("_")])
    mod = importlib.import_module("rlbench.tasks.%s" % name)
    mod = importlib.reload(mod)
    task_class = getattr(mod, class_name)
    return task_class


def load_episodes() -> Dict[str, Any]:
    with resources.open_text(
        "physmani_bench.resources",
        "episodes.json",
        encoding="utf-8",
    ) as fid:
        return json.load(fid)


def get_cam_param(low_dim_obs_path: str, cam_name: str, frame_id: int = 0) -> Dict:
    data = io_utils.read_pkl(low_dim_obs_path)
    misc_dict = data._observations[frame_id].misc
    return {
        "intrinsics": misc_dict[f'{cam_name}_camera_intrinsics'],
        "extrinsics": misc_dict[f'{cam_name}_camera_extrinsics'],
        "cam_name": cam_name,
        "near": misc_dict[f'{cam_name}_camera_near'],
        "far": misc_dict[f'{cam_name}_camera_far'],
    }


def get_cam_param_from_pkl(pose_path: str) -> Dict:
    view_dict = io_utils.read_pkl(pose_path)
    return {
        'intrinsics': view_dict['intrinsic'],
        'extrinsics': view_dict['extrinsic'],
        'near': view_dict['near'],
        'far': view_dict['far'],
    }


def extrinsic_rlbench_to_colmap(extrinsics):
    R = extrinsics[:3, :3]
    t = extrinsics[:3, 3]

    R_inv = R.T
    R_flip = Rotation.from_euler('z', 180, degrees=True).as_matrix()
    R_inv = R_flip @ R_inv
    t_inv = -R_inv @ t

    return R_inv.T, t_inv


def focal2fov(focal, pixels):
    return 2 * math.atan(pixels / (2 * focal))


def getWorld2View2(R, t, translate=np.array([.0, .0, .0]), scale=1.0):
    Rt = np.zeros((4, 4))
    Rt[:3, :3] = R.transpose()
    Rt[:3, 3] = t
    Rt[3, 3] = 1.0

    C2W = np.linalg.inv(Rt)
    cam_center = C2W[:3, 3]
    cam_center = (cam_center + translate) * scale
    C2W[:3, 3] = cam_center
    Rt = np.linalg.inv(C2W)
    return np.float32(Rt)


def getProjectionMatrix(znear, zfar, fovX, fovY):
    tanHalfFovY = math.tan((fovY / 2))
    tanHalfFovX = math.tan((fovX / 2))

    top = tanHalfFovY * znear
    bottom = -top
    right = tanHalfFovX * znear
    left = -right

    P = torch.zeros(4, 4)

    z_sign = 1.0

    P[0, 0] = 2.0 * znear / (right - left)
    P[1, 1] = 2.0 * znear / (top - bottom)
    P[0, 2] = (right + left) / (right - left)
    P[1, 2] = (top + bottom) / (top - bottom)
    P[3, 2] = z_sign
    P[2, 2] = z_sign * zfar / (zfar - znear)
    P[2, 3] = -(zfar * znear) / (zfar - znear)
    return P


def normalize_rgb(rgb):
    '''
    Args:
        rgb in range [-1,1]
    Return:
        rgb in range [0,1]
    '''
    return (rgb + 1) / 2


def convert_cam_param_to_gs_format(
        cam_param_dict: Dict,
        device: torch.device,
    ) -> Dict:
    cam_extrinsics = cam_param_dict['extrinsics']
    cam_intrinsics = cam_param_dict['intrinsics']
    znear = cam_param_dict['near']
    zfar = cam_param_dict['far']
    R, T = extrinsic_rlbench_to_colmap(cam_extrinsics)
    focal_length_x, focal_length_y = abs(cam_intrinsics[0,0]), abs(cam_intrinsics[1,1])
    height, width = 256, 256
    FoVy = focal2fov(focal_length_y, height)
    FoVx = focal2fov(focal_length_x, width)
    trans=np.array([0.0, 0.0, 0.0])
    scale=1.0
    world_view_transform = torch.tensor(getWorld2View2(R, T, trans, scale)).transpose(0, 1)
    projection_matrix = getProjectionMatrix(
        znear=znear,
        zfar=zfar, fovX=FoVx,
        fovY=FoVy).transpose(0, 1)
    full_proj_transform = (
        world_view_transform.unsqueeze(0).bmm(projection_matrix.unsqueeze(0))).squeeze(0)
    camera_center = world_view_transform.inverse()[3, :3]

    # 计算内参 K（从 FoV 和分辨率恢复 fx, fy, cx, cy）
    fx = 0.5 * width / math.tan(FoVx * 0.5)
    fy = 0.5 * height / math.tan(FoVy * 0.5)
    cx = width * 0.5
    cy = height * 0.5
    K = torch.tensor(
        [
            [fx, 0.0, cx],
            [0.0, fy, cy],
            [0.0, 0.0, 1.0],
        ],
        device=device,
        dtype=torch.float32,
    )

    view_dict = {
        "FoVx": FoVx,
        "FoVy": FoVy,
        "image_height": height,
        "image_width": width,
        "world_view_transform": world_view_transform.to(device),
        "full_proj_transform": full_proj_transform.to(device),
        "camera_center": camera_center.to(device),
        "K": K,  # 内参矩阵 [3, 3]
        "R": R,
        "T": T,
        "znear": znear,
        "zfar": zfar,
        "rlbench_cam_param_dict": cam_param_dict,
    }
    return view_dict


def convert_depth_to_pcd(depth_m: torch.Tensor, view_dict: Dict) -> torch.Tensor:
    cam_param_dict = view_dict['rlbench_cam_param_dict']
    return VisionSensor.pointcloud_from_depth_and_camera_params(
        depth_m,
        cam_param_dict['extrinsics'],
        cam_param_dict['intrinsics'],
    )


class Mover:

    def __init__(self, task, env):
        self._task = task
        self._env = env

    def __call__(self, action):
        action_collision = np.ones(action.shape[0]+1)
        action_collision[:-1] = action
        obs, reward, terminate = self._task.step(action_collision)
        return obs, reward, terminate, []


class DiscreteZeroStep(Discrete):

    def _actuate(self, scene, action):
        done = False
        while not done:
            done = scene.robot.gripper.actuate(action, velocity=0.2)
            scene.pyrep.step()
            # scene.task.step()

    def action(self, scene, action):
        assert_action_shape(action, self.action_shape(scene.robot))
        if 0.0 > action[0] > 1.0:
            raise InvalidActionError(
                'Gripper action expected to be within 0 and 1.')
        open_condition = all(
            x > 0.9 for x in scene.robot.gripper.get_open_amount())
        current_ee = 1.0 if open_condition else 0.0
        action = float(action[0] > 0.5)

        if current_ee != action:
            done = False
            if not self._detach_before_open:
                self._actuate(scene, action)
            if action == 0.0 and self._attach_grasped_objects:
                # If gripper close action, the check for grasp.
                for g_obj in scene.task.get_graspable_objects():
                    scene.robot.gripper.grasp(g_obj)
            else:
                # If gripper open action, the check for un-grasp.
                scene.robot.gripper.release()
            if self._detach_before_open:
                self._actuate(scene, action)
            if action == 1.0:
                # Step a few more times to allow objects to drop
                for _ in range(10):
                    scene.pyrep.step()
                    # scene.task.step()

def get_action_traj(path) -> np.ndarray:
    '''
    Args:
        path: ArmConfigurationPath
    Returns:
        np.ndarray, shape: (N, 7)
    '''
    def _set_joints(path, positions):
        [sim.simSetJointPosition(jh, p)  # type: ignore
         for jh, p in zip(path._arm._joint_handles, positions)]
        [j.set_joint_target_position(p)  # type: ignore
         for j, p in zip(path._arm.joints, positions)]
        return

    if len(path._path_points) <= 0:
        raise RuntimeError("Can't visualise a path with no points.")
    tip = path._arm.get_tip()
    init_angles = path._arm.get_joint_positions()
    action_traj = []
    joint_traj = []
    is_model = path._arm.is_model()
    if not is_model:
        path._arm.set_model(True)
    prior = sim.simGetModelProperty(path._arm.get_handle())
    p = prior | sim.sim_modelproperty_not_dynamic
    # Disable the dynamics
    sim.simSetModelProperty(path._arm._handle, p)
    with utils.step_lock:
        sim.simExtStep(True)  # Have to step for changes to take effect
    _set_joints(path, path._path_points[0: len(path._arm.joints)])
    for i in range(len(path._arm.joints), len(path._path_points),
                    len(path._arm.joints)):
        points = path._path_points[i:i + len(path._arm.joints)]
        _set_joints(path, points)
        p = list(tip.get_pose()) # x,y,z,qx,qy,qz,qw
        action_traj.append(p)
        joint_traj.append(points)
    _set_joints(path, init_angles)
    with utils.step_lock:
        sim.simExtStep(True)  # Have to step for changes to take effect
    # Re-enable the dynamics
    sim.simSetModelProperty(path._arm._handle, prior)
    path._arm.set_model(is_model)
    return np.array(action_traj), np.array(joint_traj)

class MoveArmThenGripperFixedSteps(MoveArmThenGripper):
    """The arm action is first applied, followed by the gripper action. """

    def action(self, scene, action: np.ndarray, N: int = 10):
        np.set_printoptions(precision=3, suppress=True)
        arm_act_size = np.prod(self.arm_action_mode.action_shape(scene))
        arm_action = np.array(action[:arm_act_size])
        ee_action = np.array(action[arm_act_size:arm_act_size+1])
        ignore_collisions = bool(action[arm_act_size+1:arm_act_size+2])
        # Move arm
        try:
            # Here N = N-1 is to rest 1 step for moving gripper
            after_arm_N = self.arm_action_mode.action(scene, arm_action, ignore_collisions, N=N-1)
        except:
            print(f"Warning: failed to move arm. N = {N}")
            after_arm_N = N-1
        print(f"after_arm_N = {after_arm_N}")
        # Check if task already succeeded after arm movement
        # If so, we don't need to execute resting steps or gripper action
        success, terminate = scene.task.success()
        if success:
            print(f"Task succeeded after arm movement, skipping resting steps and gripper action")
            return
        # Here range(N-1) is to reset 1 step for moving gripper
        for i in range(after_arm_N, 0, -1):
            # Move the rest steps
            scene.step()
            logger = scene.task.logger
            logger.log_demo(
                obs=scene.get_observation(),
                scene=scene,
                task=scene.task,
                action=action,
            )
            success, terminate = scene.task.success()
            # If the task succeeds while traversing path, then break early
            if success:
                break
            print(f"resting {i} steps")
        # Move gripper
        self.gripper_action_mode.action(scene, ee_action)
        scene.step()
        logger = scene.task.logger
        logger.log_demo(
            obs=scene.get_observation(),
            scene=scene,
            task=scene.task,
            action=action,
        )
        N = N - 1
        print(f"one step gripper")
        return

class EndEffectorPoseViaPlanningFixedSteps(EndEffectorPoseViaPlanning):
    def __init__(self, add_noise=False, bool_log_demo=True, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.add_noise = add_noise
        self.bool_log_demo = bool_log_demo

    def action(
        self,
        scene,
        action,
        ignore_collisions: bool = True,
        N: int = 10,
        min_dist: float = 0.01,
    ):
        def modify_path(path):
            # take 10 to 10+N action points
            cartesian_wp_array, joint_wp_array = get_action_traj(path)
            cartesian_wp_array = cartesian_wp_array[10:]
            joint_wp_array = joint_wp_array[10:]
            modified_cartesian_wp_array = []
            modified_joint_wp_array = []
            for i in range(len(cartesian_wp_array)):
                if i == 0:
                    modified_cartesian_wp_array.append(cartesian_wp_array[i])
                    modified_joint_wp_array.append(joint_wp_array[i])
                    continue
                dist = np.linalg.norm(
                    np.array(cartesian_wp_array[i][:3]) - np.array(modified_cartesian_wp_array[-1][:3]))
                if dist > min_dist:
                    if self.add_noise:
                        try:
                            ee_noise_std = 0.02 # 2 cm for x/y/z dim
                            noise = np.random.normal(0, ee_noise_std, 7)
                            cartesian_wp = cartesian_wp_array[i] + noise
                            joint_wp = scene.robot.arm.solve_ik_via_jacobian(cartesian_wp[:3], quaternion=cartesian_wp[3:])
                        except IKError:
                            print(f"Warning: Failed to add noise in execution. Using original cartesian_wp.")
                            cartesian_wp, joint_wp = cartesian_wp_array[i], joint_wp_array[i]
                    else:
                        cartesian_wp, joint_wp = cartesian_wp_array[i], joint_wp_array[i]
                    modified_cartesian_wp_array.append(cartesian_wp)
                    modified_joint_wp_array.append(joint_wp)
            cartesian_wp_array = np.array(modified_cartesian_wp_array)
            joint_wp_array = np.array(modified_joint_wp_array)
            if joint_wp_array.shape[0] < N:
                print(f"Warning: joint_wp_array.shape[0] < N, {joint_wp_array.shape[0]} < {N}")
            path._path_points = np.asarray(joint_wp_array.reshape(-1))
            return path

        assert_action_shape(action, (7,))
        assert_unit_quaternion(action[3:])
        if not self._absolute_mode and self._frame != 'end effector':
            action = calculate_delta_pose(scene.robot, action)
        relative_to = None if self._frame == 'world' else scene.robot.arm.get_tip()
        self._quick_boundary_check(scene, action)

        colliding_shapes = []
        if not ignore_collisions:
            if self._robot_shapes is None:
                self._robot_shapes = scene.robot.arm.get_objects_in_tree(
                    object_type=ObjectType.SHAPE)
            # First check if we are colliding with anything
            colliding = scene.robot.arm.check_arm_collision()
            if colliding:
                # Disable collisions with the objects that we are colliding with
                grasped_objects = scene.robot.gripper.get_grasped_objects()
                colliding_shapes = [
                    s for s in scene.pyrep.get_objects_in_tree(
                        object_type = ObjectType.SHAPE) if (
                            s.is_collidable() and
                            s not in self._robot_shapes and
                            s not in grasped_objects and
                            scene.robot.arm.check_arm_collision(
                                s))]
                [s.set_collidable(False) for s in colliding_shapes]

        try:
            # try once with collision checking (if ignore_collisions is true)
            try:
                path = scene.robot.arm.get_path(
                    action[:3],
                    quaternion=action[3:],
                    ignore_collisions=ignore_collisions,
                    relative_to=relative_to,
                    trials=100,
                    max_configs=10,
                    max_time_ms=10,
                    trials_per_goal=5,
                    algorithm=Algos.RRTConnect
                )
            except ConfigurationPathError as e:
                if ignore_collisions:
                    raise InvalidActionError(
                        'A path could not be found. Most likely due to the target '
                        'being inaccessible or a collison was detected.') from e
                else:
                    # try once more with collision checking disabled
                    path = scene.robot.arm.get_path(
                        action[:3],
                        quaternion=action[3:],
                        ignore_collisions=True,
                        relative_to=relative_to,
                        trials=100,
                        max_configs=10,
                        max_time_ms=10,
                        trials_per_goal=5,
                        algorithm=Algos.RRTConnect
                    )
        except ConfigurationPathError as e:
            # raise InvalidActionError(
            #     'A path could not be found. Most likely due to the target '
            #     'being inaccessible or a collison was detected.') from e
            print('A path could not be found. Most likely due to the target being inaccessible or a collison was detected.')
            path = None
        if path is not None:
            path = modify_path(path)
        done = False
        while N > 0 and not done:
            if path is not None:
                done = path.step()
            else:
                done = False
            scene.step()
            if self._callable_each_step is not None:
                # Record observations
                self._callable_each_step(scene.get_observation())
            logger = scene.task.logger
            logger.log_demo(
                obs=scene.get_observation(),
                scene=scene,
                task=scene.task,
                action=action,
            )
            success, terminate = scene.task.success()
            # If the task succeeds while traversing path, then break early
            # IMPORTANT: We need to decrement N before break, because we've already executed a step
            # The return value should reflect the remaining steps after executing the current step
            N -= 1
            if success and self._callable_each_step is None:
                print(f"moving arm, success=True, remaining N = {N}")
                break
            print(f"moving arm, N = {N}")
        return N

def obs_to_attn_from_sensor(obs, camera_sensor):
    extrinsics_44 = torch.from_numpy(
        camera_sensor.get_matrix()
    ).float()
    extrinsics_44 = torch.linalg.inv(extrinsics_44)
    intrinsics_33 = torch.from_numpy(
        camera_sensor.get_intrinsic_matrix()
    ).float()
    intrinsics_34 = F.pad(intrinsics_33, (0, 1, 0, 0))
    gripper_pos_3 = torch.from_numpy(obs.gripper_pose[:3]).float()
    gripper_pos_41 = F.pad(gripper_pos_3, (0, 1), value=1).unsqueeze(1)
    points_cam_41 = extrinsics_44 @ gripper_pos_41

    proj_31 = intrinsics_34 @ points_cam_41
    proj_3 = proj_31.float().squeeze(1)
    u = int((proj_3[0] / proj_3[2]).round())
    v = int((proj_3[1] / proj_3[2]).round())

    return u, v

def obs_to_attn(obs, camera):
    extrinsics_44 = torch.from_numpy(
        obs.misc[f"{camera}_camera_extrinsics"]
    ).float()
    extrinsics_44 = torch.linalg.inv(extrinsics_44)
    intrinsics_33 = torch.from_numpy(
        obs.misc[f"{camera}_camera_intrinsics"]
    ).float()
    intrinsics_34 = F.pad(intrinsics_33, (0, 1, 0, 0))
    gripper_pos_3 = torch.from_numpy(obs.gripper_pose[:3]).float()
    gripper_pos_41 = F.pad(gripper_pos_3, (0, 1), value=1).unsqueeze(1)
    points_cam_41 = extrinsics_44 @ gripper_pos_41

    proj_31 = intrinsics_34 @ points_cam_41
    proj_3 = proj_31.float().squeeze(1)
    u = int((proj_3[0] / proj_3[2]).round())
    v = int((proj_3[1] / proj_3[2]).round())

    return u, v

def transform(obs_dict, scale_size=(0.75, 1.25), augmentation=False):
    apply_depth = len(obs_dict.get("depth", [])) > 0
    apply_pc = len(obs_dict["pc"]) > 0
    apply_mask = len(obs_dict["mask"]) > 0
    num_cams = len(obs_dict["rgb"])

    obs_rgb = []
    obs_depth = []
    obs_pc = []
    obs_mask = []

    for i in range(num_cams):
        rgb = torch.tensor(obs_dict["rgb"][i]).float().permute(2, 0, 1)
        mask = torch.tensor(obs_dict["mask"][i]).float().permute(2, 0, 1) if apply_mask else None
        depth = (
            torch.tensor(obs_dict["depth"][i]).float().permute(2, 0, 1)
            if apply_depth
            else None
        )
        pc = (
            torch.tensor(obs_dict["pc"][i]).float().permute(2, 0, 1) if apply_pc else None
        )

        if augmentation:
            raise NotImplementedError()  # Deprecated

        # normalise to [-1, 1]
        rgb = rgb / 255.0
        rgb = 2 * (rgb - 0.5)

        obs_rgb += [rgb.float()]
        if depth is not None:
            obs_depth += [depth.float()]
        if pc is not None:
            obs_pc += [pc.float()]
        if mask is not None:
            obs_mask += [mask.float()]
    obs = obs_rgb + obs_depth + obs_pc + obs_mask
    return torch.cat(obs, dim=0)


# Identify way-point in each RLBench Demo
def _is_stopped(demo, i, obs, stopped_buffer, delta):
    next_is_not_final = i == (len(demo) - 2)
    # gripper_state_no_change = i < (len(demo) - 2) and (
    #     obs.gripper_open == demo[i + 1].gripper_open
    #     and obs.gripper_open == demo[i - 1].gripper_open
    #     and demo[i - 2].gripper_open == demo[i - 1].gripper_open
    # )
    gripper_state_no_change = i < (len(demo) - 2) and (
        obs.gripper_open == demo[i + 1].gripper_open
        and obs.gripper_open == demo[max(0, i - 1)].gripper_open
        and demo[max(0, i - 2)].gripper_open == demo[max(0, i - 1)].gripper_open
    )
    small_delta = np.allclose(obs.joint_velocities, 0, atol=delta)
    stopped = (
        stopped_buffer <= 0
        and small_delta
        and (not next_is_not_final)
        and gripper_state_no_change
    )
    return stopped


def keypoint_discovery(demo: Demo, stopping_delta=0.1) -> List[int]:
    episode_keypoints = []
    prev_gripper_open = demo[0].gripper_open
    stopped_buffer = 0

    for i, obs in enumerate(demo):
        stopped = _is_stopped(demo, i, obs, stopped_buffer, stopping_delta)
        stopped_buffer = 4 if stopped else stopped_buffer - 1
        # If change in gripper, or end of episode.
        last = i == (len(demo) - 1)
        if i != 0 and (obs.gripper_open != prev_gripper_open or last or stopped):
            episode_keypoints.append(i)
        prev_gripper_open = obs.gripper_open

    if (
        len(episode_keypoints) > 1
        and (episode_keypoints[-1] - 1) == episode_keypoints[-2]
    ):
        episode_keypoints.pop(-2)

    return episode_keypoints

def pointcloud_from_depth_and_camera_params_inplace(
        depth: np.ndarray, extrinsics: np.ndarray,
        intrinsics: np.ndarray,
        cache_key: tuple = None) -> np.ndarray:
    """
    Memory-friendly conversion from depth (meters) to world point cloud.
    Avoids large concatenations/reshapes and computes in-place in float32.
    Consistent with (have checked with 1k data frames)
        from pyrep.objects import VisionSensor
        pcd = VisionSensor.pointcloud_from_depth_and_camera_params()
        pcd = np.ascontiguousarray(pcd, dtype=np.float32)
    """
    assert depth.ndim == 2, "depth must be HxW"
    H, W = depth.shape
    # Extract intrinsics
    if intrinsics.shape[0] >= 3 and intrinsics.shape[1] >= 3:
        fx = float(intrinsics[0, 0])
        fy = float(intrinsics[1, 1])
        cx = float(intrinsics[0, 2])
        cy = float(intrinsics[1, 2])
    else:
        raise ValueError(f'Invalid intrinsics shape: {intrinsics.shape}')
    # Normalized pixel grid (cached)
    key = cache_key if cache_key is not None else (H, W, fx, fy, cx, cy)
    if key in _UV_CACHE:
        u_norm, v_norm = _UV_CACHE[key]
    else:
        u = np.arange(W, dtype=np.float32)
        v = np.arange(H, dtype=np.float32)
        uu, vv = np.meshgrid(u, v)  # (H, W)
        u_norm = (uu - cx) / fx
        v_norm = (vv - cy) / fy
        _UV_CACHE[key] = (u_norm, v_norm)
    # Camera coordinates
    depth = depth.astype(np.float32, copy=False)
    x = u_norm * depth
    y = v_norm * depth
    z = depth
    # Camera-to-world transform from extrinsics
    R = extrinsics[:3, :3].astype(np.float32, copy=False)
    t = extrinsics[:3, 3].astype(np.float32, copy=False)
    # Allocate output and fill in-place
    pcd = np.empty((H, W, 3), dtype=np.float32)
    pcd[..., 0] = R[0, 0] * x + R[0, 1] * y + R[0, 2] * z + t[0]
    pcd[..., 1] = R[1, 0] * x + R[1, 1] * y + R[1, 2] * z + t[1]
    pcd[..., 2] = R[2, 0] * x + R[2, 1] * y + R[2, 2] * z + t[2]
    return pcd