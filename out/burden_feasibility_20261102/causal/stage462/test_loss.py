"""Verify exactly which top-level losses reach the control networks."""
import sys
from types import SimpleNamespace
from unittest.mock import patch

import torch

import train462 as T


def test_local():
    saved = (T.local.settings, T.local.prepare, T.local.OwnMatches.add)
    try:
        with patch.dict(sys.modules, {"warm": SimpleNamespace(cb=SimpleNamespace(nearest_neighbours=None))}), patch.object(T.previous, "train"):
            T.control("local", "-", "--seed", "42")
            x = torch.tensor(3., requires_grad=True)
            y = torch.tensor(4., requires_grad=True)
            loss = T.local.OwnMatches.add(SimpleNamespace(now=torch.tensor(4.)), x.square(), y.square(), x, 2)
            loss.backward()
            assert x.grad is None and y.grad == 32 and loss == 64
    finally:
        T.local.settings, T.local.prepare, T.local.OwnMatches.add = saved


def test_schedule():
    rows = [dict(step=2000, ratio=5), dict(step=4000, ratio=20)]
    for step, expected in [(1, 5), (2000, 5), (3000, 10), (4000, 20)]:
        assert abs(T.schedule(rows, step) - expected) < 1e-9


if __name__ == "__main__":
    test_schedule()
    test_local()
    print("Loss isolation and schedule passed")
