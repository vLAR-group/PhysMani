"""PhysMani benchmark conventions.

Code references use PhysMani-3DDA commit:
d6e15abbbde45e92cf885671448600a3ff1b6d06
"""

# Reference: online_evaluation_rlbench/evaluate_policy.py:84
ACTION_DIM = 8

# Reference: scripts/exp/physmani_eval/eval_sim_3dafdprfv6_nogateadapter_client.sh:31
CAMERAS = ("front", "8", "16", "36")

# Reference: online_evaluation_rlbench/evaluate_policy.py:38
IMAGE_SIZE = (256, 256)

# Reference: datasets_module/dataset_engine.py:435
WRIST_CAMERA_FORBIDDEN = True

# Reference: utils/utils_with_rlbench.py:712
DT = 0.05

# Reference: utils/utils_with_rlbench.py:1518
# Each row has 3D xyz + 6D velocity; None means N is variable.
VELMAP_PC_SHAPE = (None, 9)
