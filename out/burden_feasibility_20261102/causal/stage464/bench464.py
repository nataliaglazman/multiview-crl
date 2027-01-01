"""Memory and seconds of one training step's networks at the real size, kept against computed again; the gradients agree. Random numbers, no scan.   python bench464.py PEOPLE"""
import sys, time
from types import SimpleNamespace

import numpy as np
import torch

import local464 as M
import warm

n, dev = int(sys.argv[1]), "cuda"
M.U.WEIGHT = 4.
model = SimpleNamespace(encoder=None, encoder_v1=None)
warm.ae_arm(model, 42, 2, 192, 512, True); warm.cut_residual_channel(model)
nets = [e.to(dev) for e in (model.encoder, model.encoder_v1)]
torch.manual_seed(0)
small = M.U.Unmoved(512, M.CHANNELS, M.L.shares(np.load("../stage421/boxes421.npz")["GEO256"], M.EDGE)).to(dev)
clean, moved = (torch.randn(2 * n, 1, 192, 192, 192, device=dev) for _ in range(2))
ps, first = [p for e in (*nets, small) for p in e.parameters()], None
for name, kind in (("one match alone", None), ("computed again", True), ("kept", False)):
    try:
        for i in range(4):
            if i == 1:
                torch.cuda.synchronize(); t = time.time()
            torch.cuda.reset_peak_memory_stats()
            pair = torch.stack([e(v).flatten(1) for e, v in zip(nets, moved.chunk(2))])
            loss = (torch.cdist(pair[0], pair[1]) / 100).logsumexp(1).mean()
            if kind is not None:
                M.AGAIN = kind
                loss = loss + 4 * M.term(small, nets, pair, clean)
            for p in ps:
                p.grad = None
            loss.backward()
        torch.cuda.synchronize()
        print(f"{name}: {torch.cuda.max_memory_allocated() / 2**30:.1f} GB in use at most, of which scans {2 * clean.nbytes / 2**30:.1f}; {(time.time() - t) / 3:.2f} s a step; loss {float(loss):.6f}", flush=True)
        if kind is not None:
            g = torch.cat([p.grad.flatten() for p in ps]).cpu()
            if first is not None:
                print(f"gradients: largest distance {float((g - first).abs().max()):.1e}, largest gradient {float(first.abs().max()):.1e}")
            first = g
    except torch.OutOfMemoryError:
        print(name, "does not fit")
