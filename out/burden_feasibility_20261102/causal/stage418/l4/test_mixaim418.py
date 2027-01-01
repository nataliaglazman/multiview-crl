"""Attempt L4's loss: at lam = 1 attempt L's; at lam = 0 the partners'; straight in between for a fixed code.   PYTHONPATH=l4:g1:l1 python test_mixaim418.py"""
import types

import local415
import numpy as np
import torch

BASE = local415.SmallMatches


def made(module, small, targets, w):
    local415.SmallMatches, local415.WEIGHT = BASE, 4.0
    warm = types.SimpleNamespace(Bank=type("Bank", (), {"images": lambda self, i, d: None, "__len__": lambda self: len(targets)}), imix_infonce=lambda *a: torch.zeros(()))
    module.switch_on(warm, targets, small, "both", lambda *a, **k: None)
    net = local415.SmallMatches(16, 8, w)
    return warm, net


import aim418
import mixaim418

rng, n = np.random.default_rng(0), 32
w = rng.random((5, 4**3)); w /= w.sum(1, keepdims=True)
targets, who, p = rng.standard_normal((50, 12)), rng.permutation(50)[:n], rng.permutation(n)
torch.manual_seed(0)
code, maps = torch.randn(2, n, 16), torch.randn(2, n, 8, 4, 4, 4)
for small in (0.0, 4.0):
    wa, a = made(aim418, small, targets, w)
    wb, b = made(mixaim418, small, targets, w)
    for layer in a.say:
        torch.nn.init.normal_(layer.weight)
    b.load_state_dict(a.state_dict())
    wa.Bank().images(who, None); wb.Bank().images(who, None)
    a.seen = list(maps); usual = a(code)

    def mixed(view, lam, c, m):
        b.seen, b.blend = list(maps), (view, m)
        wb.imix_infonce(c, code[1 - view], p, lam, .1, None)
        return b(code)

    for view in (0, 1):
        assert torch.allclose(mixed(view, 1.0, code[view], maps[view]), usual, rtol=1e-6), (small, view, "lam 1")
        assert torch.allclose(mixed(view, 0.0, code[view][p], maps[view][p]), usual, rtol=1e-5), (small, view, "lam 0")
        assert not torch.allclose(mixed(view, .3, code[view], maps[view]), usual, rtol=1e-3), "the partner's numbers do not count"
print("MIXED AIM PASSES")
