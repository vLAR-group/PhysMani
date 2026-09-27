import os
import torch
import random
import json
import pickle
import numpy as np
import subprocess
import open3d as o3d
from typing import List
from PIL import Image, ImageDraw, ImageFont
from pathlib import Path

def fix_random_seed(seed: int) -> None:
    os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
    torch.manual_seed(0)
    random.seed(0)
    np.random.seed(0)
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True)
    return

def disable_deterministic_algorithms() -> None:
    os.environ.pop('CUBLAS_WORKSPACE_CONFIG', None)
    torch.backends.cudnn.benchmark = True
    torch.use_deterministic_algorithms(False)
    return

def write_gif(image_list: List[np.ndarray], path: Path):
    image_list = [Image.fromarray(image) for image in image_list]
    image_list[0].save(path, save_all=True, append_images=image_list[1:], duration=100, loop=0)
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

def read_image(path: str) -> np.ndarray:
    """
    Reads an image from the given path and returns it as a numpy array.
    """
    with Image.open(path) as img:
        return np.array(img)

def write_image(image, path: str) -> None:
    Image.fromarray(image).save(path)
    return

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

def sample_points(N: int, target_N: int) -> List[int]:
    """
    Uniformly samples target_N indices from range(N).
    If target_N >= N, sample with replacement.
    Otherwise, sample without replacement.
    """
    if target_N >= N:
        # Sample with replacement
        return np.random.choice(N, target_N, replace=True).tolist()
    else:
        # Sample without replacement
        return np.random.choice(N, target_N, replace=False).tolist()

def write_pkl(obj, path: str) -> None:
    """
    Saves a Python object to a file using pickle.
    """
    with open(path, 'wb') as f:
        pickle.dump(obj, f)

def read_pkl(path: str):
    """
    Loads a Python object from a pickle file.
    """
    with open(path, 'rb') as f:
        return pickle.load(f)

def write_npz(obj, path: str) -> None:
    np.savez_compressed(path, **obj)
    return

def read_npz(path: str) -> dict:
    return np.load(path)

def encode_image_from_float_to_uint8(image: np.ndarray) -> np.ndarray:
    '''
    Args:
        image: Any Shape in range [0, 1]
    Returns:
        image: Same Shape in range [0, 255]
    '''
    assert image.min() >= 0.0 and image.max() <= 1.0
    return (image * 255.0).astype(np.uint8)

def decode_image_from_uin8_to_float(image: np.ndarray) -> np.ndarray:
    '''
    Args:
        image: Any Shape in range [0, 255]
    Returns:
        image: Same Shape in range [0, 1]
    '''
    assert image.min() >= 0 and image.max() <= 255
    image = image.astype(np.float32)
    return image / 255.0

from rlbench.backend.utils import float_array_to_rgb_image, image_to_float_array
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
    

def decode_depth_from_uin8_to_float(
    depth_rgb: np.ndarray,
    bool_metric: bool = False,
    near: float = None,
    far: float = None,
    ) -> np.ndarray:
    '''
    Args:
        depth_rgb (H, W, 3): Depth in RGB format uint8
    Returns:
        depth (H, W): Depth in meters
    '''
    assert depth_rgb.min() >= 0 and depth_rgb.max() <= 255
    assert len(depth_rgb.shape) == 3 and depth_rgb.shape[2] == 3
    # 先把 RGB 编码恢复成归一化深度（对应 encode 里的 depth_norm）
    depth_norm = image_to_float_array(depth_rgb, scale_factor=DEPTH_SCALE)
    if not bool_metric:
        # 返回 [0, 1] 归一化深度
        return depth_norm
    # 将 [0, 1] 归一化深度还原回 metric 深度 [near, far]
    assert near is not None and far is not None
    depth_m = depth_norm * (far - near) + near
    return depth_m

def write_ply(filename: str, xyzs: np.ndarray, rgbs: np.ndarray=None) -> None:
    """Write a point cloud to a .ply file.
    Args:
        filename: Path to the .ply file.
        xyzs: (N, 3) array of points.
    """
    if isinstance(xyzs, torch.Tensor):
        xyzs = xyzs.cpu().numpy()
    if isinstance(rgbs, torch.Tensor):
        rgbs = rgbs.cpu().numpy()
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(xyzs)
    if rgbs is not None:
        pcd.colors = o3d.utility.Vector3dVector(rgbs)
    o3d.io.write_point_cloud(filename, pcd)
    return

def write_json(obj: dict, path: str) -> None:
    """
    Writes a dictionary to a JSON file.

    Args:
        obj (dict): The dictionary to write to the file.
        path (str): The file path where the JSON will be saved.

    Returns:
        None
    """
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(obj, f, ensure_ascii=False, indent=4)
    return

def read_json(path: str) -> dict:
    """
    Reads a JSON file and returns its contents as a dictionary.

    Args:
        path (str): The file path from which to read the JSON.

    Returns:
        dict: The dictionary containing the JSON data.
    """
    with open(path, 'r', encoding='utf-8') as f:
        return json.load(f)

def write_txt(path: Path, text: List[str]):
    with open(path, "w") as fid:
        for line in text:
            fid.write(line + "\n")
    return

def read_txt(path: str) -> str:
    with open(path, 'r') as f:
        return f.read()
