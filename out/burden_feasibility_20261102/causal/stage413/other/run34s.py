"""Rule 13 of attempt 34: run26.py's 'train none' with another learning rate.   run34s.py LR BANK RUN cold STEPS EVERY ..."""
import sys

import torch

LR, plain = float(sys.argv[1]), torch.optim.AdamW


def adamw(parameters, lr, **more):
    if lr != 1e-4 or more:
        raise SystemExit(f"REFUSED: the trainer's own rate is {lr}, {more}")
    print("learning rate", LR, flush=True)
    return plain(parameters, lr=LR)


torch.optim.AdamW = adamw
import run26  # noqa: E402

sys.exit(run26.train("none", "-", *sys.argv[2:]))
