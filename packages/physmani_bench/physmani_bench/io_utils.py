import json
import pickle
from pathlib import Path
from typing import TYPE_CHECKING, Dict

import numpy as np
from PIL import Image

from physmani_bench.episode_types import (
    LowDimObsDemo,
    LowDimObservation,
)

if TYPE_CHECKING:
    import torch

    Instructions = Dict[str, Dict[int, torch.Tensor]]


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


def read_json(path: Path):
    with open(path, 'r', encoding='utf-8') as f:
        return json.load(f)


def write_pkl(data: Dict, path: Path,):
    with open(path, "wb") as fid:
        pickle.dump(data, fid)
    return


class _LegacyLowDimUnpickler(pickle.Unpickler):
    """Resolve historical low-dimensional types to package classes."""

    def find_class(self, module, name):
        if module == "utils.common_utils":
            if name == "LowDimObsDemo":
                return LowDimObsDemo
            if name == "LowDimObservation":
                return LowDimObservation
        return super().find_class(module, name)


def read_pkl(path: Path):
    with open(path, "rb") as fid:
        data: Instructions = _LegacyLowDimUnpickler(fid).load()
    return data


def read_image(path: str) -> np.ndarray:
    """
    Reads an image from the given path and returns it as a numpy array.
    """
    with Image.open(path) as img:
        return np.array(img)


def write_image(image: np.ndarray, path: Path):
    Image.fromarray(image).save(path)
    return
