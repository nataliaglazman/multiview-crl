"""Stage 331, the picture: every graph of stage 331 for the measured values, the autoencoder, the contrastive code and the regions once more, now with its links kept,
so that a single study can be drawn. The same people, reads and studies as graph331.py, through its own functions. Nothing is trained and nothing new is scored.
The output holds only links (yes or no) and counts of people: no subject ID, no per-person value.

  python links331.py list
  python links331.py part OUT.npz --how both|T1|FLAIR --code true|A|R|E <input flags>       # cluster
  python links331.py join OUT.npz --parts DIR --result RESULT.json                          # cluster; stops unless every score equals the saved one
  python links331.py check LINKS.npz --result RESULT.json                                   # anywhere: the same comparison again, and the true links made afresh
"""
import argparse, json
from pathlib import Path
import numpy as np
import graph331 as G
import pc331 as P

PARTS = [(h, c) for h in G.HOWS for c in ("true", "A", "R", "E") if h == "both" or c != "true"]


def part(a):
    codes, ids = G.load(a)
    names, m, rows, held = G.measured(a, ids)
    reads = [m] if a.code == "true" else [G.read(c[rows], m) for c in codes.values()]
    at, n = [names.index(x) for x in G.NODES.values()], int(held.sum())
    z, truth = P.draw(m[:, at], held, range(G.STUDIES))
    links = np.array([P.links_of(np.ones((1, n)), p[held][:, at], z)[0] for p in reads])  # (seeds, studies, 12, 12)
    np.savez_compressed(a.out, links=links, truth=truth, people=[len(rows), n])
    print(f"PART {a.how} {a.code}: links {links.shape}, {len(rows)} people, {n} held out", flush=True)


def compare(d, saved):
    """The largest difference between the scores that the kept links give and the saved ones: every study with both scans, every seed's mean with one scan."""
    gaps = {}
    for h, c in PARTS:
        f = P.f1(d[f"{h}_{c}"], d["truth"])["brain-table"][0]
        gaps[f"{h} {c}"] = float(np.abs(f - saved["study"][c]).max() if h == "both" else np.abs(f.mean(1) - saved["codes"][h][c]["seeds"]).max())
    return gaps


def join(a):
    saved, out = json.loads(Path(a.result).read_text()), {}
    for h, c in PARTS:
        with np.load(Path(a.parts) / f"{h}_{c}.npz") as d:
            assert d["people"].tolist() == saved["people"] and np.array_equal(d["truth"], out.setdefault("truth", d["truth"]))
            out[f"{h}_{c}"] = d["links"]
    out["people"] = np.array(saved["people"])
    gaps = compare(out, saved)
    assert max(gaps.values()) <= 1e-9, gaps
    assert all(v.dtype == bool for k, v in out.items() if k != "people") and out["people"].shape == (2,)
    np.savez_compressed(a.out, **out)
    print(f"JOINED {len(PARTS)} parts, {sum(v.shape[0] * v.shape[1] for k, v in out.items() if k not in ('truth', 'people'))} graphs; scores within {max(gaps.values()):.1e} of the saved ones", flush=True)


def check(a):
    saved = json.loads(Path(a.result).read_text())
    with np.load(a.out, allow_pickle=False) as d:
        d = {k: d[k] for k in d.files}
    gaps = compare(d, saved)
    truth = P.draw(np.random.default_rng(0).standard_normal((40, P.SEVEN)), np.ones(40, bool), range(saved["studies"]))[1]  # who causes what depends on the seed alone
    same = np.array_equal(truth, d["truth"]) and all(np.array_equal(v, v.swapaxes(-1, -2)) for k, v in d.items() if k not in ("truth", "people"))
    print(f"scores within {max(gaps.values()):.1e} of the saved ones; true links made afresh {'the same' if same else 'DIFFER'}: CHECK {'PASSES' if same and max(gaps.values()) <= 1e-9 else 'FAILS'}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command", choices=("list", "part", "join", "check")); p.add_argument("out", nargs="?"); p.add_argument("--how", choices=G.HOWS); p.add_argument("--code", choices=("true", "A", "R", "E"))
    for f in ("--parts", "--result", *G.FLAGS): p.add_argument(f)
    a = p.parse_args()
    print("\n".join(" ".join(x) for x in PARTS)) if a.command == "list" else {"part": part, "join": join, "check": check}[a.command](a)
