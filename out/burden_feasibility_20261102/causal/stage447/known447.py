"""Writes known447.json from the earlier stages' group results on this PC. python known447.py FOLDER_OF_430_DRAWS"""
import json
import sys
from pathlib import Path

import numpy as np

C = Path(__file__).resolve().parent.parent
HOWS, MAIN = ("side", "T1", "FLAIR"), "253, families alike"
plain, own = {}, {}
for f, pairs in ((C / "stage415/back/draws.npz", {"c": "se", "e": "qe", "n": "me"}), (C / "stage420/back/draws.npz", {"o": "a", "b": "b"}), (C / "stage421/back/draws.npz", {"x": "c", "p": "a", "y": "n"}),
                 (C / "stage428/back/draws.npz", {"w": "n1024"}), (Path(sys.argv[1]) / "draws.npz", {"f": "b64"})):
    d = np.load(f)
    assert d["seeds"].tolist() == [42, 1, 2]
    at = d["groups"].tolist().index(MAIN)
    plain |= {k: {h: d[f"{n}_{h}"][:, 0, at].tolist() for h in HOWS} for k, n in pairs.items()}
r, scan = json.loads((C / "stage424_faint/back/result.json").read_text())["readings"], {"side": "both scans", "T1": "T1", "FLAIR": "FLAIR"}
row = {"faint": "own, faintest third", "all": "own, all 253"}
for k, n in (("t", "T"), ("a", "AE")):
    plain[k] = {h: r[f"{n}; {scan[h]}; plain R2, all 253"]["copies"] for h in HOWS}
    own[k] = {h: {q: float(np.mean(r[f"{n}; {scan[h]}; {t}"]["copies"])) for q, t in row.items()} for h in HOWS}
s = json.loads((C / "stage418/own/back/result.json").read_text())["rows"]
for title, x, y in (("(d) 1 mm, last step", "x", "p"), ("(c) matched pair, as it is", "c", "e"), ("(a) contrastive - tuned autoencoder", None, "a")):
    for h, t in (("side", "both scans"), ("one", "one scan")):
        for q in row:
            for k, side in ((x, "first"), (y, "second")):
                if k:
                    v = s[f"{title} | {t} | {q}"][side]
                    old = own.setdefault(k, {}).setdefault(h, {}).setdefault(q, v)
                    assert abs(old - v) < 1e-9, (k, h, q, old, v)
(C / "stage447/known447.json").write_text(json.dumps({"plain": plain, "own": own}, indent=1))
print({k: round(float(np.mean(v["side"])), 3) for k, v in plain.items()}, {k: {q: round(v["side"][q], 4) for q in row} for k, v in own.items()})
