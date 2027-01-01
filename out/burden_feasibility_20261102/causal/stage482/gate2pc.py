"""Stage 482, gate 2 as AMENDMENT_2.md has it: every kind of piece made again on the PC against stage 433's, the two label levels that hang on ties apart. Group numbers only.   python gate2pc.py O ADNI"""
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

O, S = Path(sys.argv[1]), Path(sys.argv[2]) / "stage433"
MARKERS, HOWS, GROUPS, OLD = ("ptau217", "ab42_40", "nfl", "tau_ent", "tau_meta"), ("side", "T1", "FLAIR"), ("blood", "nfl", "tau"), "ceqrabw"
gap = lambda x, y: float(np.nanmax(np.abs(np.asarray(x, float) - np.asarray(y, float)), initial=0))  # noqa: E731
far, seen = defaultdict(float), defaultdict(int)


def note(kind, v):
    far[kind], seen[kind] = max(far[kind], v), seen[kind] + 1


for n in ("c42", "e42"):
    note("seven measures", gap(np.load(O / f"control/seven/{n}.npy"), np.load(S / f"seven/{n}.npy")))
    for kind, files in (("graph scores", [f"parts/{n}_{h}.npz" for h in HOWS]), ("marker nodes", [f"seven/node_{n}_{m}.npz" for m in MARKERS])):
        for f in files:
            with np.load(O / "control" / f) as x, np.load(S / f) as y:
                assert set(x.files) == set(y.files)
                note(kind, max(gap(x[k], y[k]) for k in x.files))
    for g in GROUPS:
        with np.load(O / f"control/reads/{n}_{g}.npz") as x, np.load(S / f"reads/{n}_{g}.npz") as y:
            assert set(x.files) == set(y.files)
            for k in x.files:
                level, what = k.split("|")[2:]
                note("NOT READ: readings with scanner settings out" if level in ("settings", "both") else "shuffled markers" if what in ("shuffled", "smallest") else "marker readings", gap(x[k], y[k]))
for f in sorted((S / "reads").glob("link_*.npz")):
    with np.load(O / "reads" / f.name) as x, np.load(f) as y:
        for k in x.files:
            if "|" in k and k[0] in OLD:
                note("link tests", gap(x[k][:2], y[k][:2]))
assert seen["link tests"] == 25 * 3 * 7 and seen["graph scores"] == 6 and seen["marker nodes"] == 10
used = {k: v for k, v in far.items() if not k.startswith("NOT READ")}
out = {"largest difference by kind": dict(far), "looked at": dict(seen), "ok": max(used.values()) <= 1e-6, "rule": "AMENDMENT_2.md"}
first = O / "control_first.json"
if not first.exists():
    first.write_text((O / "control.json").read_text())
(O / "control.json").write_text(json.dumps(out, indent=1))
print(json.dumps(out, indent=1))
