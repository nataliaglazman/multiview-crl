"""Stage 482, gate 4: parts A and B counted again. The marker numbers by stage 433's second program (again433.py, as it is) with the new network; the graph scores here, with that program's reader and a PC written out below.
Shared with the first program: who the people are, their folds and measures, and the made-up studies (their causes and tables). Group numbers only.

  python recount482.py codes|count|links|compare|graph O --adni A [--name g42]"""
import argparse
import json
import math
from itertools import combinations
from pathlib import Path
from statistics import NormalDist

import numpy as np

import again433 as R

NAME = "contrastive + agnostic fine detail"
R.FILES["g"] = "stage476/exports/adni_n4_96_codebatch_predict0_aimpairs476F_c512_20k_j1p5_aeenc_scanonly_s42_step20000.npz"  # one copy for all three seeds
R.NAMES["g"] = NAME
R.PAIRS = ("gc", "ge", "gq", "gr", "qc", "re", "ce")
SEVEN = ("ST154SV", "ST37SV", "ST128SV", "ST29SV", "ST24TA", "ST61SV", "ST56SA")


def codes(a):
    """The older networks' saved counts of stage 433 stand in; the new network's one copy in all three places."""
    (a.o / "again").mkdir(exist_ok=True)
    for k in "ceqrabw":
        for s in R.SEEDS:
            if not (a.o / f"again/{k}{s}.npz").exists():
                (a.o / f"again/{k}{s}.npz").symlink_to((a.adni / f"stage433/again/{k}{s}.npz").resolve())
    R.count(argparse.Namespace(**{**vars(a), "name": "g42"}))
    for s in (1, 2):
        if not (a.o / f"again/g{s}.npz").exists():
            (a.o / f"again/g{s}.npz").symlink_to((a.o / "again/g42.npz").resolve())


def links_kept(x, crit):
    """Stable PC on the columns of x: a link goes when some set of present neighbours leaves a partial correlation too small for Fisher's z."""
    n, p = x.shape
    c, on = np.corrcoef(x.T), {i: set(range(p)) - {i} for i in range(p)}
    for d in range(p - 1):
        if max(len(v) for v in on.values()) <= d:
            break
        then = {i: sorted(v) for i, v in on.items()}
        for i, j in combinations(range(p), 2):
            if j not in on[i]:
                continue
            for side, other in ((i, j), (j, i)):
                gone = False
                for s in combinations([k for k in then[side] if k != other], d):
                    at = [i, j, *s]
                    inv = np.linalg.inv(c[np.ix_(at, at)])
                    r = -inv[0, 1] / math.sqrt(inv[0, 0] * inv[1, 1])
                    if math.sqrt(n - d - 3) * abs(math.atanh(max(-.999999999, min(.999999999, r)))) < crit:
                        gone = True
                        break
                if gone:
                    on[i].discard(j), on[j].discard(i)
                    break
    return on


def graph(a):
    """F1 of the links between the seven measures as read from both scans and the made-up tables, everyone unseen once."""
    import pc331 as P
    import read384 as Q

    names = [m["name"] for m in json.loads((Path(P.__file__).parent.parent / "stage371/measures371.json").read_text())["measures"]]
    p = Q.people_of(a.o, "all")
    m = p.y[:, [names.index(x) for x in SEVEN]]
    m = (m - m.mean(0)) / m.std(0)
    x, read = R.code_of(a.adni, a.name)[p.rows], np.zeros(m.shape)
    for fit, out in p.folds:
        for j in range(7):
            read[out, j] = R.reader(x[fit], m[fit, j], x[out])
    z, truth = P.draw(m, p.held, range(400))
    crit, scores = NormalDist().inv_cdf(.975), []
    for table, true in zip(z, truth):
        got = links_kept(np.column_stack([read[p.held], table]), crit)
        hit = extra = missed = 0
        for i in range(7):
            for j in range(7, 12):
                there, real = j in got[i], bool(true[i, j] or true[j, i])
                hit, extra, missed = hit + (there and real), extra + (there and not real), missed + (real and not there)
        scores.append(2 * hit / max(2 * hit + extra + missed, 1))
    (a.o / f"again/graph_{a.name}.json").write_text(json.dumps({"F1": float(np.mean(scores)), "studies": len(scores)}))
    print("AGAIN GRAPH", a.name, float(np.mean(scores)), flush=True)


def compare(a):
    R.compare(a)
    out = json.loads((a.o / "again.json").read_text())
    far = {}
    for n in ("g42", "c42", "e42"):
        with np.load(a.o / f"parts/{n}_side.npz") as d:
            far[n] = [json.loads((a.o / f"again/graph_{n}.json").read_text())["F1"], float(d["score"][0])]
    out["graph scores, second and first program"] = far
    out["agrees"] = bool(out["agrees"] and max(abs(x - y) for x, y in far.values()) <= .002)
    (a.o / "again.json").write_text(json.dumps(out, indent=1))
    print("SECOND PROGRAM", "AGREES" if out["agrees"] else "DIFFERS", json.dumps(far), flush=True)


if __name__ == "__main__":
    q = argparse.ArgumentParser()
    q.add_argument("what", choices=("codes", "links", "compare", "graph"))
    q.add_argument("o", type=Path)
    q.add_argument("--adni", type=Path, required=True)
    q.add_argument("--name")
    a = q.parse_args()
    {"codes": codes, "links": R.links, "compare": compare, "graph": graph}[a.what](a)
