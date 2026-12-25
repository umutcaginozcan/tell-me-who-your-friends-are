"""gnnspam: data sensitivity of GNN-transformer text classifiers.

Importing this package applies the CPU guard *before* numpy / torch are loaded,
and redirects every cache into the project folder.
"""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CPU_THREADS = int(os.environ.get("GNNSPAM_THREADS", "8"))

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
           "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_v] = str(CPU_THREADS)
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ.setdefault("HF_HOME", str(ROOT / ".cache" / "hf"))
os.environ.setdefault("TORCH_HOME", str(ROOT / ".cache" / "torch"))
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".cache" / "mpl"))
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")


def _lower_priority():
    """Run below normal priority so the machine stays responsive (Windows)."""
    try:
        import ctypes
        k32 = ctypes.windll.kernel32
        k32.SetPriorityClass(k32.GetCurrentProcess(), 0x00004000)  # BELOW_NORMAL
    except Exception:
        pass


_lower_priority()
