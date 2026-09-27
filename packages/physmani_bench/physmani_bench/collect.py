"""Expert episode collection utilities for PhysMani."""

import torch

def get_expert_info(task):
    task_name = task.name
    if task_name == "reach_single_moving_target_on_the_table":
        from rlbench.tasks.reach_single_moving_target_on_the_table import get_expert_info as fn
        task.disable_expert_plan()
        return fn(task, bool_return_path=False)
    elif task_name == "pick_moving_target_on_the_table":
        from rlbench.tasks.pick_moving_target_on_the_table import get_expert_info as fn
        task.disable_expert_plan()
        return fn(task, bool_return_path=False)
    elif task_name == "place_cups_on_rotating_frame":
        from rlbench.tasks.place_cups_on_rotating_frame import get_expert_info as fn
        task.disable_expert_plan()
        return fn(task, bool_return_path=False)
    elif task_name == "remove_cups_from_rotating_frame":
        from rlbench.tasks.remove_cups_from_rotating_frame import get_expert_info as fn
        task.disable_expert_plan()
        return fn(task, bool_return_path=False)
    elif task_name == "put_rubbish_in_moving_bin":
        from rlbench.tasks.put_rubbish_in_moving_bin import get_expert_info as fn
        task.disable_expert_plan()
        return fn(task, bool_return_path=False)
    elif task_name == "push_moving_button":
        from rlbench.tasks.push_moving_button import get_expert_info as fn
        task.disable_expert_plan()
        return fn(task, bool_return_path=False)
    elif task_name == 'moving_basketball_in_hoop':
        from rlbench.tasks.moving_basketball_in_hoop import get_expert_info as fn
        task.disable_expert_plan()
        return fn(task, bool_return_path=False)
    elif task_name == 'moving_basketcube_in_hoop':
        from rlbench.tasks.moving_basketball_in_hoop import get_expert_info as fn
        task.disable_expert_plan()
        return fn(task, bool_return_path=False)
    elif task_name == 'moving_colorful_basketball_in_hoop':
        from rlbench.tasks.moving_colorful_basketball_in_hoop import get_expert_info as fn
        task.disable_expert_plan()
        return fn(task, bool_return_path=False)    
    elif task_name == 'moving_basketball_in_hoop_high_speed':
        from rlbench.tasks.moving_basketball_in_hoop_high_speed import get_expert_info as fn
        task.disable_expert_plan()
        return fn(task, bool_return_path=False)
    elif task_name == "insert_onto_rotating_peg":
        from rlbench.tasks.insert_onto_rotating_peg import get_expert_info as fn
        task.disable_expert_plan()
        return fn(task, bool_return_path=False)
    elif task_name == "beat_the_rotating_buzz":
        from rlbench.tasks.beat_the_rotating_buzz import get_expert_info as fn
        task.disable_expert_plan()
        return fn(task, bool_return_path=False)
    elif task_name == "close_moving_box":
        from rlbench.tasks.close_moving_box import get_expert_info as fn
        task.disable_expert_plan()
        return fn(task, bool_return_path=False)
    elif task_name == "reach_single_moving_target_on_the_table_high_speed":
        from rlbench.tasks.reach_single_moving_target_on_the_table_high_speed import get_expert_info as fn
        task.disable_expert_plan()
        err_msg = "Error: the max_velocity is not 3 or the max_acceleration is not 12"
        assert task.robot.arm.max_velocity == 3, err_msg
        assert task.robot.arm.max_acceleration == 12, err_msg
        return fn(task, bool_return_path=False)
    elif task_name == "pick_moving_target_on_the_table_high_speed":
        from rlbench.tasks.pick_moving_target_on_the_table_high_speed import get_expert_info as fn
        task.disable_expert_plan()
        err_msg = "Error: the max_velocity is not 3 or the max_acceleration is not 12"
        assert task.robot.arm.max_velocity == 3, err_msg
        assert task.robot.arm.max_acceleration == 12, err_msg
        return fn(task, bool_return_path=False)
    elif task_name == "place_cups_on_rotating_frame_high_speed":
        from rlbench.tasks.place_cups_on_rotating_frame_high_speed import get_expert_info as fn
        task.disable_expert_plan()
        err_msg = "Error: the max_velocity is not 3 or the max_acceleration is not 12"
        assert task.robot.arm.max_velocity == 3, err_msg
        assert task.robot.arm.max_acceleration == 12, err_msg
        return fn(task, bool_return_path=False)
    elif task_name == "remove_cups_from_rotating_frame_high_speed":
        from rlbench.tasks.remove_cups_from_rotating_frame_high_speed import get_expert_info as fn
        task.disable_expert_plan()
        err_msg = "Error: the max_velocity is not 3 or the max_acceleration is not 12"
        assert task.robot.arm.max_velocity == 3, err_msg
        assert task.robot.arm.max_acceleration == 12, err_msg
        return fn(task, bool_return_path=False)
    elif task_name == "beat_the_rotating_buzz_high_speed":
        from rlbench.tasks.beat_the_rotating_buzz_high_speed import get_expert_info as fn
        task.disable_expert_plan()
        err_msg = "Error: the max_velocity is not 3 or the max_acceleration is not 12"
        assert task.robot.arm.max_velocity == 3, err_msg
        assert task.robot.arm.max_acceleration == 12, err_msg
        return fn(task, bool_return_path=False)
    elif task_name == "insert_onto_rotating_peg_high_speed":
        from rlbench.tasks.insert_onto_rotating_peg_high_speed import get_expert_info as fn
        task.disable_expert_plan()
        err_msg = "Error: the max_velocity is not 3 or the max_acceleration is not 12"
        assert task.robot.arm.max_velocity == 3, err_msg
        assert task.robot.arm.max_acceleration == 12, err_msg
        return fn(task, bool_return_path=False)
    elif task_name == "push_moving_button_high_speed":
        from rlbench.tasks.push_moving_button_high_speed import get_expert_info as fn
        task.disable_expert_plan()
        err_msg = "Error: the max_velocity is not 3 or the max_acceleration is not 12"
        assert task.robot.arm.max_velocity == 3, err_msg
        assert task.robot.arm.max_acceleration == 12, err_msg
        return fn(task, bool_return_path=False)
    elif task_name == "put_rubbish_in_moving_bin_high_speed":
        from rlbench.tasks.put_rubbish_in_moving_bin_high_speed import get_expert_info as fn
        task.disable_expert_plan()
        err_msg = "Error: the max_velocity is not 3 or the max_acceleration is not 12"
        assert task.robot.arm.max_velocity == 3, err_msg
        assert task.robot.arm.max_acceleration == 12, err_msg
        return fn(task, bool_return_path=False)
    else:
        raise ValueError(f"Invalid task name: {task_name}")

class ExpertActioner:

    def __init__(
        self,
        policy=None,
        instructions=None,
        apply_cameras=("left_shoulder", "right_shoulder", "wrist"),
        action_dim=7,
        predict_trajectory=True,
        device="cuda",
    ):
        self._policy = policy
        self._instructions = instructions
        self._apply_cameras = apply_cameras
        self._action_dim = action_dim
        self._predict_trajectory = predict_trajectory
        self._actions = {}
        self._instr = None
        self._task_str = None
        self._device = torch.device(device)

        if self._policy is not None:
            self._policy.eval()

    @property
    def device(self):
        if self._policy is None:
            return self._device
        if self._policy.__class__.__name__ == "PolicyClient":
            return torch.device("cuda:0")
        return next(self._policy.parameters()).device

    @torch.no_grad()
    def predict(self, task,
                interpolation_length=None, step_id=None, save_dir=None, real_episode_dir=None, logger=None, **kwargs):
        """
        Args:
            rgbs: (bs, num_hist, num_cameras, 3, H, W)
            pcds: (bs, num_hist, num_cameras, 3, H, W)
            gripper: (B, nhist, output_dim)
            interpolation_length: an integer

        Returns:
            {"action": torch.Tensor, "trajectory": torch.Tensor}
        """
        print("Predicting expert action")
        task = task._task
        expert_info = get_expert_info(task)
        task.stage = expert_info['stage']
        return {
            "trajectory": expert_info['trajectory'],
            "stage": expert_info['stage'],
        }