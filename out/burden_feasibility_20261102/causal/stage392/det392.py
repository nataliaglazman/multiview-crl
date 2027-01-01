"""Test only: peel392.py under PyTorch's deterministic algorithms (as stage 301's det301.py); TRAINER names the checksum of the trainer that is first on PYTHONPATH."""
import os
import sys

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import torch

torch.use_deterministic_algorithms(True)
torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = True, False
import peel392

peel392.TRAINER_SHA = os.environ.get("TRAINER", peel392.TRAINER_SHA)
sys.exit(peel392.main())
