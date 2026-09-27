import os
import torch
import numpy as np
import subprocess
from PIL import Image, ImageDraw, ImageFont
from pathlib import Path


def disable_deterministic_algorithms() -> None:
    os.environ.pop('CUBLAS_WORKSPACE_CONFIG', None)
    torch.backends.cudnn.benchmark = True
    torch.use_deterministic_algorithms(False)
    return

def log_git_status(log_file: Path) -> None:
    """
    Logs the current Git status, branch, latest commit, and full diff against HEAD to a log file.

    Args:
        log_file (Path): Path to the log file where the Git status will be written.

    Returns:
        None
    """
    try:
        # Ensure the log directory exists
        log_file.parent.mkdir(parents=True, exist_ok=True)

        with open(log_file, "w") as f:
            # Write the current branch name
            branch_name = subprocess.check_output(["git", "rev-parse", "--abbrev-ref", "HEAD"], text=True).strip()
            f.write(f"Branch: {branch_name}\n")

            # Write the latest commit hash and message
            latest_commit = subprocess.check_output(["git", "log", "-1", "--pretty=format:%H %s"], text=True).strip()
            f.write(f"Latest Commit: {latest_commit}\n")

            # Write the full diff against HEAD
            diff_process = subprocess.Popen(
                ["git", "diff", "HEAD"],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True
            )
            stdout, stderr = diff_process.communicate()

            f.write("Diff against HEAD:\n")
            if stdout:
                f.write(stdout)
            else:
                f.write("No changes\n")

            if stderr:
                print(f"Error while generating diff: {stderr}")

        print(f"Git status and diff logged to {log_file}")
    except subprocess.CalledProcessError as e:
        print(f"Error executing Git command: {e}")
    except Exception as e:
        print(f"Unexpected error: {e}")

def write_text_on_image(image: np.ndarray, text: str, font_size: int = 20, color: tuple = (255, 0, 0)) -> np.ndarray:
    """
    Write text on an image using Pillow.

    Args:
        image (np.ndarray): Input image (H, W, 3), dtype: uint8.
        text (str): Text to write on the image.
        font_size (int, optional): Font size of the text. Default is 20.
        color (tuple, optional): Text color in RGB format. Default is (255, 0, 0) (red).

    Returns:
        np.ndarray: Image with text written on it.
    """
    # Convert numpy array to PIL Image
    pil_image = Image.fromarray(image)
    draw = ImageDraw.Draw(pil_image)

    # Load a default font
    try:
        font = ImageFont.truetype("arial.ttf", font_size)
    except IOError:
        font = ImageFont.load_default()

    # Define text position
    text_x, text_y = 10, 10

    # Add text to the image
    draw.text((text_x, text_y), text, fill=color, font=font)

    # Convert PIL Image back to numpy array
    return np.array(pil_image)

def encode_image_from_float_to_uint8(image: np.ndarray) -> np.ndarray:
    '''
    Args:
        image: Any Shape in range [0, 1]
    Returns:
        image: Same Shape in range [0, 255]
    '''
    assert image.min() >= 0.0 and image.max() <= 1.0
    return (image * 255.0).astype(np.uint8)


from rlbench.backend.utils import float_array_to_rgb_image
from rlbench.backend.const import DEPTH_SCALE

def encode_depth_from_float_to_uint8(
    depth: np.ndarray,
    bool_metric: bool = False,
    near: float = None,
    far: float = None,
) -> np.ndarray:
    '''
    Args:
        depth (H, W): 
    Returns:
        depth (H, W, 3): Depth in RGB format uint8
    '''
    if not bool_metric:
        # depth 已经是 [0, 1] 的归一化深度
        assert depth.min() >= 0.0 and depth.max() <= 1.0
        depth_norm = depth
    else:
        # 将 metric 深度 [near, far] 线性归一化到 [0, 1]
        assert near is not None and far is not None
        depth_norm = (depth - near) / (far - near)
        # 理论上应当已经在 [0, 1]，数值边缘做一下 clamp 更安全
        depth_norm = np.clip(depth_norm, 0.0, 1.0)
    depth_rgb = float_array_to_rgb_image(depth_norm, scale_factor=DEPTH_SCALE)
    return np.array(depth_rgb).astype(np.uint8)
