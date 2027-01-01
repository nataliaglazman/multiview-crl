"""Test only: runs a script with at most S424_CAP GB of graphics memory (PyTorch refuses to take more: a real out-of-memory error), under deterministic algorithms, because the lab PC's card is shared.   python cap424.py SCRIPT ARGS"""
import os
import runpy
import sys

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import torch  # noqa: E402

torch.use_deterministic_algorithms(True)
torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = True, False
if torch.cuda.is_available():
    torch.cuda.set_per_process_memory_fraction(float(os.environ["S424_CAP"]) * 2**30 / torch.cuda.get_device_properties(0).total_memory)
sys.argv = sys.argv[1:]
runpy.run_path(sys.argv[0], run_name="__main__")
if torch.cuda.is_available():
    print(f"cap424: most memory taken by PyTorch {torch.cuda.max_memory_reserved() / 2**20:.0f} MiB", file=sys.stderr)
