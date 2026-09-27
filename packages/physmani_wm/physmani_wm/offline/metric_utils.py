import torch
import numpy as np
import time
from . import common_utils
from torch.utils.tensorboard import SummaryWriter
from physmani_wm.metric_utils import (
    compute_l2error_ts,
    compute_psnr,
    compute_psnr_ts,
)


class MetricLogger:
    def __init__(self, log_dir, enable_log: bool = True):
        self._data = {}
        self._t0_dict = {}
        self._log_dir = log_dir
        self._tb_writer = SummaryWriter(log_dir)
        self._enable_log = enable_log
        return
    
    def tik(self, name: str):
        if not self._enable_log:
            return
        assert name not in self._t0_dict
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        self._t0_dict[name] = time.time()
        return
    
    def tok(self, name: str):
        if not self._enable_log:
            return
        assert name in self._t0_dict
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t1 = time.time()
        t0 = self._t0_dict[name]
        t = t1 - t0
        if f"time_{name}" not in self._data:
            self._data[f"time_{name}"] = []
        self._data[f"time_{name}"].append(t)
        del self._t0_dict[name]
        return
    
    def log(self, name: str, val: float):
        if name not in self._data:
            self._data[name] = []
        self._data[name].append(val)
        return
    
    def log_tb(self, name: str, iter: int, val: float):
        if not self._enable_log:
            return
        self._tb_writer.add_scalar(name, val, iter)
        return
    
    def save(self, path: str=None):
        if path is None:
            path = Path(self.log_dir) / "metric_dict.json"
        common_utils.write_json(self._data, path)
