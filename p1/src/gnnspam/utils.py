import json
import random
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import torch
import yaml

from . import CPU_THREADS, ROOT

torch.set_num_threads(CPU_THREADS)
try:
    torch.set_num_interop_threads(2)
except RuntimeError:
    pass

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def seed_all(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_cfg(dataset: str) -> dict:
    with open(ROOT / "configs" / f"{dataset}.yaml", encoding="utf-8") as f:
        return yaml.safe_load(f)


def art_dir(dataset: str, seed: int, rate: float | None = None, enc_tag: str = "") -> Path:
    d = ROOT / "artifacts" / dataset / f"seed{seed}"
    if rate is not None:
        d = d / (f"rate{rate:g}" + (f"_{enc_tag}" if enc_tag else ""))
    d.mkdir(parents=True, exist_ok=True)
    return d


_TIMES: dict[str, float] = {}


@contextmanager
def timed(name: str, gpu: bool = False):
    """Wall-clock timer; `gpu=True` entries are summed into the GPU budget log."""
    t0 = time.time()
    yield
    dt = time.time() - t0
    _TIMES[name] = _TIMES.get(name, 0.0) + dt
    print(f"[time] {name}: {dt:.1f}s", flush=True)
    if gpu:
        log = ROOT / "results" / "gpu_time_log.jsonl"
        log.parent.mkdir(exist_ok=True)
        with open(log, "a", encoding="utf-8") as f:
            f.write(json.dumps({"name": name, "seconds": round(dt, 2)}) + "\n")
