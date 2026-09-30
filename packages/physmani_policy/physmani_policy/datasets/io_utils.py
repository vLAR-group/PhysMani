import os

import numpy as np
from rlbench.backend.const import DEPTH_SCALE
from rlbench.backend.utils import image_to_float_array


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
