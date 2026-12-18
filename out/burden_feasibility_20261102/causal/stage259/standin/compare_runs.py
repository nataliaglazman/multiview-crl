"""Scratch: are two warm.py runs the same computation? Compares every tensor of model.pt and report.json's history."""
import json, sys
from pathlib import Path
import torch

def flat(x, prefix=""):
    if isinstance(x, dict):
        for k, v in x.items():
            yield from flat(v, f"{prefix}{k}.")
    elif torch.is_tensor(x):
        yield prefix[:-1], x
    else:
        yield prefix[:-1], x

def same(a, b):
    A, B = (dict(flat(torch.load(Path(r) / "model.pt", map_location="cpu"))) for r in (a, b))
    if A.keys() != B.keys():
        return f"keys differ: {sorted(set(A) ^ set(B))[:6]}"
    worst, n = 0.0, 0
    for k in A:
        if torch.is_tensor(A[k]):
            n += 1
            if A[k].shape != B[k].shape:
                return f"shape differs at {k}"
            worst = max(worst, float((A[k].double() - B[k].double()).abs().max()) if A[k].numel() else 0.0)
        elif A[k] != B[k]:
            return f"value differs at {k}: {A[k]} {B[k]}"
    ha, hb = (json.loads((Path(r) / "report.json").read_text())["history"] for r in (a, b))
    return f"{n} tensors, largest difference {worst:.3g}; report histories {'equal' if ha == hb else 'DIFFER'} ({len(ha)} rows)"

base = sys.argv[1]
for other in sys.argv[2:]:
    print(f"{Path(base).name} vs {Path(other).name}: {same(base, other)}")
