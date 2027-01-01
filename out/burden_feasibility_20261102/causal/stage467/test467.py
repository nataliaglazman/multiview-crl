"""The decision rule and the second program on group draws with a known answer. No scans, no people."""
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

import score467 as S

ROWS = [f"{h}|{x}|all" for h in ("side", "T1") for x in ("whole", "own")] + ["side|bias|all"]
BASE = {"t": .283, "a": .238, "e": .247, "k": .32, "o": .321, "g": .315, "q": .33, "r": .32, "s": .32}


def world(h, u, v, d, wide=.004, each=(0, 0, 0)):
    r = np.random.default_rng(1)
    level = BASE | {"h": h, "u": u, "v": v, "d": d}
    people = r.standard_normal((len(level), 1001)) * wide
    people[:, 0] = 0
    return {f"{k}|{row}": np.array([m + people[i] + (each[j] if k == "h" else 0) for j in range(3)]) for i, (k, m) in enumerate(level.items()) for row in ROWS}


cases = [
    ("a clear lead", world(.335, .315, .317, .32), "WORTH TRAINING", "LEADS"),
    ("lead over the tuned autoencoder only", world(.335, .315, .325, .32), "NOT WORTH TRAINING", "LEADS"),
    ("lead below the line", world(.328, .315, .315, .32), "NOT WORTH TRAINING", None),
    ("level", world(.316, .315, .315, .31, .001), "NOT WORTH TRAINING", "ABOUT THE SAME"),
    ("the autoencoder leads", world(.30, .32, .32, .29), "NOT WORTH TRAINING", "AUTOENCODER LEADS"),
    ("two small-matches networks do better", world(.335, .315, .315, .336), "NOT WORTH TRAINING", "LEADS"),
    ("one seed behind", world(.335, .315, .315, .32, each=(.03, .03, -.05)), "NOT WORTH TRAINING", "CAN'T TELL"),
    ("wide interval", world(.335, .315, .315, .32, .03), "NOT WORTH TRAINING", "CAN'T TELL"),
]
for name, draws, want, first in cases:
    out = S.answer(draws)
    got = out["words"]["1, against the tuned autoencoder"]
    assert out["answer"] == want and first in (None, got), (name, out["answer"], out["words"])
    assert out["differences"]["h-u|side|bias|all"]["lead"] * out["differences"]["h-u|side|whole|all"]["lead"] < 0, "bias is turned"
    with tempfile.TemporaryDirectory() as t:
        np.savez(Path(t) / "groups.npz", **draws)
        (Path(t) / "result.json").write_text(json.dumps(out))
        run = lambda: subprocess.run([sys.executable, str(Path(__file__).with_name("recount467.py")), t], capture_output=True, text=True)
        assert run().returncode == 0, name
        out["differences"]["h-u|side|whole|all"]["lead"] += 1e-6
        (Path(t) / "result.json").write_text(json.dumps(out))
        assert run().returncode != 0, "the second program must see a changed number"
    print("ok:", name)

# the cut: 256 strongest components keep the products between people of a code that has no more than 256 directions
r = np.random.default_rng(0)
x = (r.standard_normal((2, 700, 200)) @ r.standard_normal((2, 200, 512))).astype(np.float32)
z = (x - x[:, :500].mean(1, keepdims=True)) / x[:, :500].std(1, keepdims=True)
y = S.R.top(x, 500, 256)
assert np.abs(y[0] @ y[0].T - z[0] @ z[0].T).max() < 2e-2 * np.abs(z[0] @ z[0].T).max()
assert .999 < S.kept(x, 500) <= 1.001
assert y[:, :500].std(1).max() / y[:, :500].std(1).min() < 1.6
print("ALL PASS")
