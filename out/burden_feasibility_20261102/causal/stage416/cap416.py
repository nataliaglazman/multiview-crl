"""Test only: runs a script with at most S416_CAP GB of graphics memory (PyTorch refuses to take more) and reads codes 4 people at a time in place of 32, because the lab PC's card is shared.   python cap416.py SCRIPT ARGS"""
import os
import runpy
import sys

import torch

if torch.cuda.is_available():
    torch.cuda.set_per_process_memory_fraction(float(os.environ["S416_CAP"]) * 2**30 / torch.cuda.get_device_properties(0).total_memory)
sys.argv = sys.argv[1:]
sys.path[0] = os.path.dirname(os.path.abspath(sys.argv[0]))
import warm  # noqa: E402  the trainer (or the export's copy) that is first on PYTHONPATH; the file is not changed

for f in (warm.features, warm.recalibrated_pool):
    f = getattr(f, "__wrapped__", f)
    assert f.__defaults__[0] == 32
    f.__defaults__ = (4, *f.__defaults__[1:])
runpy.run_path(sys.argv[0], run_name="__main__")
