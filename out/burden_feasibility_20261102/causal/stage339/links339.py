"""Stage 339, the picture: the 1 mm graphs once more with their links kept, so that one study can be drawn (stage 331's links331.py did this for the 2 mm codes). The same people, reads and
studies as one339.py's graph test, both scans. Nothing is trained and nothing new is scored. The output holds only links (yes or no) and counts of people: no subject ID, no per-person value.

  python links339.py part OUT.npz --kind true|P1t|R1|F16 <input flags>     # cluster
  python links339.py join OUT.npz --parts DIR --saved DIR                  # cluster; stops unless every study's score equals the saved one
"""
import argparse
from pathlib import Path

import numpy as np

import graph331 as G
import one339 as O
import pc331 as P

KINDS = {"true": "true", "P1t": "A", "R1": "R", "F16": "E"}  # this stage's name: the name that stage 331's fig_adni.py draws by


def part(a):
    a.how = "both"
    if a.kind == "true":
        a.code = "true"
        codes, ids = G.load(a)
    else:
        reps, ids = O.load(a.adni, a.kind)
        codes = {k: O.B.block(r, a.how) for k, r in reps.items()}
    names, m, rows, held = G.measured(a, ids)
    reads = [m] if a.kind == "true" else [G.read(c[rows], m) for c in codes.values()]
    at, n = [names.index(x) for x in G.NODES.values()], int(held.sum())
    z, truth = P.draw(m[:, at], held, range(G.STUDIES))
    links = np.array([P.links_of(np.ones((1, n)), p[held][:, at], z)[0] for p in reads])  # (runs, studies, 12, 12)
    np.savez_compressed(a.out, links=links, truth=truth, people=[len(rows), n])
    print(f"PART {a.kind}: links {links.shape}, {len(rows)} people, {n} held out", flush=True)


def join(a):
    out, far = {}, 0.0
    for kind, letter in KINDS.items():
        with np.load(Path(a.parts) / f"{kind}.npz") as d, np.load(Path(a.saved) / f"graph_{kind}_both_0of1.npz") as s:
            assert np.array_equal(d["truth"], out.setdefault("truth", d["truth"])) and d["people"].tolist() == s["people"].tolist()
            mine = P.f1(d["links"], d["truth"])["brain-table"][0]
            assert mine.shape == s["study"].shape, (mine.shape, s["study"].shape)
            far = max(far, float(np.abs(mine - s["study"]).max()))
            out[f"both_{letter}"], out["people"] = d["links"], d["people"]
    assert far <= 1e-9, f"a score does not repeat: {far}"
    np.savez_compressed(a.out, **out)
    print(f"JOINED {len(KINDS)} codes; every study's score within {far:.1e} of the saved one", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command", choices=("part", "join")); p.add_argument("out"); p.add_argument("--kind", choices=KINDS)
    for f in ("--parts", "--saved", *G.FLAGS):
        p.add_argument(f)
    a = p.parse_args()
    {"part": part, "join": join}[a.command](a)
