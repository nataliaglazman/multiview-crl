"""Set-up numbers for the second version's made-up codes: averages only, and neither kind of code is predicted from the other.   python setup388.py ADNI FILES.json"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

TRAIN, PEOPLE = 1121, 1552
adni, files, first = Path(sys.argv[1]), json.loads(Path(sys.argv[2]).read_text()), None


def components(x, share):
    x = (x - x.mean(0)) / np.maximum(x.std(0), 1e-12)
    v = np.linalg.svd(x, compute_uv=False) ** 2
    return int(np.searchsorted(np.cumsum(v) / v.sum(), share) + 1)


for name in ("regions_42", "regions_1", "regions_2", "whole_42", "whole_1", "whole_2"):
    path, sha = files[name]
    assert hashlib.sha256((adni / path).read_bytes()).hexdigest().startswith(sha), name
    with np.load(adni / path) as d:
        ids = np.concatenate([d[f"ids_{s}"].astype(str) for s in ("train", "val", "test")])
        code = np.concatenate([d[f"code_{s}"] for s in ("train", "val", "test")], 1).astype(np.float64)
    first = ids if first is None else first
    assert code.shape == (2, PEOPLE, 512) and np.array_equal(ids, first), name
    out = {}
    for who, rows in (("train", slice(0, TRAIN)), ("new", slice(TRAIN, PEOPLE))):
        a, b = code[0, rows], code[1, rows]
        a, b = a - a.mean(0), b - b.mean(0)
        r = (a * b).sum(0) / np.sqrt((a ** 2).sum(0) * (b ** 2).sum(0))
        out[f"match_{who}"] = [round(float(v), 4) for v in (r.mean(), *np.percentile(r, [10, 50, 90]))]
        out[f"pcs90_{who}"], out[f"pcs99_{who}"] = components(code[0, rows], .9), components(code[0, rows], .99)
        if name.startswith("regions"):
            for q in (.9, .99):
                out[f"one_region_pcs{round(100 * q)}_{who}"] = round(float(np.mean([components(code[0, rows][:, 32 * k:32 * k + 32], q) for k in range(16)])), 2)
    print("SETUP", name, json.dumps(out), flush=True)
print("SETUP DONE", flush=True)
