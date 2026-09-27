class LowDimObsDemo:
    def __init__(self):
        self._observations = []
        self._expert_trajectories = []

    def __getitem__(self, i):
        return self._observations[i]

    def __len__(self):
        return len(self._observations)

    def restore_state(self):
        return


class LowDimObservation:
    def __init__(self, gripper_pose, gripper_open, joint_positions, misc):
        self.gripper_pose = gripper_pose
        self.gripper_open = gripper_open
        self.joint_positions = joint_positions
        self.misc = misc
