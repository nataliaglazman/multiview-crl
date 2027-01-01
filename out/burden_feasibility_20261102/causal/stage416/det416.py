"""Test only: region416.py under PyTorch's deterministic algorithms (as stage 392's det392.py); TRAINER names the checksum of the trainer that is first on PYTHONPATH."""
import os
import sys

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import torch

torch.use_deterministic_algorithms(True)
torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = True, False
import region416

region416.TRAINER_SHA = os.environ.get("TRAINER", region416.TRAINER_SHA)
sys.exit(region416.main())
