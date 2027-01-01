"""Test only: a script under PyTorch's deterministic algorithms, with at most S426_CAP GB of graphics memory; codes are read 4 people at a time (the lab PC is shared).   python det426.py SCRIPT ARGS"""
import os
import runpy
import sys

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import torch

torch.use_deterministic_algorithms(True)
torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = True, False
if torch.cuda.is_available() and "S426_CAP" in os.environ:
    torch.cuda.set_per_process_memory_fraction(float(os.environ["S426_CAP"]) * 2**30 / torch.cuda.get_device_properties(0).total_memory)
sys.argv = sys.argv[1:]
sys.path[0] = os.path.dirname(os.path.abspath(sys.argv[0]))
import warm  # noqa: E402

for f in (warm.features, warm.recalibrated_pool):
    f = getattr(f, "__wrapped__", f)
    f.__defaults__ = (4, *f.__defaults__[1:])
if "S426_MOVES" in os.environ and sys.argv[0].endswith("run426.py"):  # fewer moves a person for the patterns, on a processor
    import detail426

    detail426.MOVES = int(os.environ["S426_MOVES"])
runpy.run_path(sys.argv[0], run_name="__main__")
