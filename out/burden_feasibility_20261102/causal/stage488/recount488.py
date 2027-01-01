"""Stage 488, gates 1, 3 and 5. The answers made a second time from the network's code and weights; parts A, B and D counted again; g against stage 482's numbers.
The marker numbers by stage 433's second program (again433.py, as it is); graph scores and marker graphs here, with that program's reader and a PC written out below. Shared with the first program: who the people are,
their folds and measures, the made-up studies, which 80% are drawn. Group numbers only.

  python recount488.py answers|codes|links|graph|nodes|compare|before O --adni A [--name s42] [--weights FILE] [--jobs J] [--known FOLDER]"""
import argparse
import json
import math
from itertools import combinations
from pathlib import Path
from statistics import NormalDist

import numpy as np

import again433 as R

NAMES = {"s": "new network, its answers", "n": "new network, its code", "g": "contrastive + agnostic fine detail"}
two = "adni_n4_96_codebatch_predict0_{}_c512_20k_j1p5_aeenc_scanonly_s42_step20000.npz"
SAVED, MINE = "stage486/local/set_said.npz", "stage488/local/said_code.npz"  # the answers as stage 486 saved them, and as made here
R.FILES.update({"s": MINE, "n": "stage481/exports/" + two.format("aimalign481"), "g": "stage476/exports/" + two.format("aimpairs476F")})  # one copy for all three seeds
R.NAMES.update(NAMES)
R.PAIRS = ("sc", "se", "nc", "ne", "sg", "sn", "ng", "gc", "ge", "sq", "sr", "qc", "re", "ce")
SEVEN = ("ST154SV", "ST37SV", "ST128SV", "ST29SV", "ST24TA", "ST61SV", "ST56SA")
SPLITS, CRIT = ("train", "val", "test"), NormalDist().inv_cdf(.975)
AGAIN = ("s42", "n42", "c42", "e42")


def alike(a, b):
    """Mean over the numbers of the correlation between two scans."""
    return float(np.mean([np.corrcoef(a[:, j], b[:, j])[0, 1] for j in range(a.shape[1])]))


def said(code, small):
    """Torch's own layer on the code as the training scaled it (over the training people), then the study's fixed turn. code: {split: (2 scans, people, numbers)}."""
    import torch

    k, units = small["say.1.weight"].shape
    layer = torch.nn.Linear(units, k).double()
    layer.load_state_dict({"weight": small["say.1.weight"], "bias": small["say.1.bias"]})
    turn = torch.linalg.qr(torch.as_tensor(np.random.default_rng(398).standard_normal((k, k))))[0]
    with torch.no_grad():
        x = {s: torch.as_tensor(np.asarray(v)).double() for s, v in code.items()}
        mean, sd = x["train"].mean(1, keepdim=True), x["train"].std(1, keepdim=True)
        return {s: (layer((v - mean) / (sd + 1e-6)) @ turn).numpy() for s, v in x.items()}


def answers(a):
    """Gate 1."""
    import read384 as Q
    import torch

    state = torch.load(a.weights, map_location="cpu", weights_only=True)
    with np.load(a.adni / R.FILES["n"]) as d:
        code = {s: d[f"code_{s}"] for s in SPLITS}
    mine = said(code, state["small"])
    np.savez(a.adni / MINE, **{f"code_{s}": v for s, v in mine.items()})
    x = {"said": np.concatenate([mine[s] for s in SPLITS], axis=1), "new": np.concatenate([code[s] for s in SPLITS], axis=1).astype(float)}
    with np.load(a.adni / SAVED) as d:
        far = float(np.abs(x["said"] - np.stack([d["t1"], d["flair"]])).max())
    p = Q.people_of(a.o, "all")
    rows, there = p.rows[p.held], json.loads((a.adni / "stage486/made.json").read_text())["mean correlation number by number"]
    same = {n: [alike(v[0][rows], v[1][rows]), there[n]] for n, v in x.items()}
    one = all(torch.equal(state["small"][f"say.0.{w}"], state["small"][f"say.1.{w}"]) for w in ("weight", "bias"))
    out = {"answers, largest distance": far, "numbers": x["said"].shape[2], "people": len(rows), "T1 and FLAIR number by number, here and in stage 486": same, "one layer for both scans": one, "step": int(state["step"])}
    out["ok"] = bool(far <= 1e-6 and max(abs(u - v) for u, v in same.values()) <= 1e-6 and one and out["step"] == 20000)
    (a.o / "gate1.json").write_text(json.dumps(out, indent=1))
    print("ANSWERS", json.dumps(out), flush=True)


def codes(a):
    """The older networks' saved counts of stage 433 stand in; each new network's one copy in all three places."""
    (a.o / "again").mkdir(exist_ok=True)
    for k in "ceqrabw":
        for s in R.SEEDS:
            if not (a.o / f"again/{k}{s}.npz").exists():
                (a.o / f"again/{k}{s}.npz").symlink_to((a.adni / f"stage433/again/{k}{s}.npz").resolve())
    for k in NAMES:
        R.count(argparse.Namespace(**{**vars(a), "name": f"{k}42"}))
        for s in (1, 2):
            if not (a.o / f"again/{k}{s}.npz").exists():
                (a.o / f"again/{k}{s}.npz").symlink_to((a.o / f"again/{k}42.npz").resolve())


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


def measured(a):
    """The people with FreeSurfer, and the seven measures, scaled."""
    import pc331 as P
    import read384 as Q

    names = [m["name"] for m in json.loads((Path(P.__file__).parent.parent / "stage371/measures371.json").read_text())["measures"]]
    p = Q.people_of(a.o, "all")
    m = p.y[:, [names.index(x) for x in SEVEN]]
    return p, (m - m.mean(0)) / m.std(0)


def seven(a, name):
    """The seven measures as this program's reader reads them from both scans, everyone unseen once."""
    p, m = measured(a)
    x, read = R.code_of(a.adni, name)[p.rows], np.zeros(m.shape)
    for fit, out in p.folds:
        for j in range(7):
            read[out, j] = R.reader(x[fit], m[fit, j], x[out])
    return read


def graph(a):
    """F1 of the links between the seven measures as read and the made-up tables."""
    import pc331 as P

    p, m = measured(a)
    read, (z, truth), scores = seven(a, a.name), P.draw(m, p.held, range(400)), []
    for table, true in zip(z, truth):
        got = links_kept(np.column_stack([read[p.held], table]), CRIT)
        hit = extra = missed = 0
        for i in range(7):
            for j in range(7, 12):
                there, real = j in got[i], bool(true[i, j] or true[j, i])
                hit, extra, missed = hit + (there and real), extra + (there and not real), missed + (real and not there)
        scores.append(2 * hit / max(2 * hit + extra + missed, 1))
    (a.o / f"again/graph_{a.name}.json").write_text(json.dumps({"F1": float(np.mean(scores)), "studies": len(scores)}))
    print("AGAIN GRAPH", a.name, float(np.mean(scores)), flush=True)


def shares(x, w):
    """Share of the subsets in which the last column keeps a link to each of the others."""
    last = x.shape[1] - 1
    return np.mean([[j in links_kept(x[v > 0], CRIT)[last] for j in range(last)] for v in w], 0)


def nodes(a):
    """Part D again: markers from the raw tables, this program's reader and PC."""
    import graph331 as G
    import pc331 as P
    from joblib import Parallel, delayed
    from scipy.stats import norm, rankdata

    import recount488 as me  # so that the workers know the new networks

    p, m = measured(a)
    read = {**dict(zip(AGAIN, Parallel(n_jobs=min(a.jobs, 4))(delayed(me.seven)(a, n) for n in AGAIN))), "true": m}
    place, jobs, out = {r: i for i, r in enumerate(p.rows.tolist())}, [], {}
    for mk, (rows, v) in R.cohort(a.adni)[0].items():
        on = [i for i, r in enumerate(rows.tolist()) if r in place and p.held[place[r]]]
        at, y = np.array([place[rows[i]] for i in on]), v[on]
        order = np.argsort(at)
        at, y = at[order], norm.ppf((rankdata(y[order]) - .5) / len(at))
        w = P.subsets(len(at), round(G.KEEP * len(at)), G.SUBSETS)
        jobs += [(n, mk, np.column_stack([s[at], y]), w) for n, s in read.items()]
    got = Parallel(n_jobs=a.jobs)(delayed(me.shares)(x, w) for _, _, x, w in jobs)
    for (n, mk, x, _), s in zip(jobs, got):
        with np.load(a.o / f"seven/node_{n}_{mk}.npz") as d:
            first, people = d["new|as in the paper|share"], int(d["new|as in the paper|n"])
        out[f"{n} {mk}"] = {"people, second and first": [len(x), people], "second": np.round(s, 4).tolist(), "first": np.round(first, 4).tolist(), "largest difference": float(np.abs(s - first).max())}
    far, same = max(v["largest difference"] for v in out.values()), all(len(set(v["people, second and first"])) == 1 for v in out.values())
    (a.o / "again_nodes.json").write_text(json.dumps({"largest difference of a share": far, "same people": same, "ok": bool(far <= .02 and same and len(out) == 25), "pieces": out}, indent=1))
    print("MARKER GRAPHS AGAIN", len(out), "largest difference of a share", round(far, 4), flush=True)


def compare(a):
    R.compare(a)
    out = json.loads((a.o / "again.json").read_text())
    far = {}
    for n in AGAIN:
        with np.load(a.o / f"parts/{n}_side.npz") as d:
            far[n] = [json.loads((a.o / f"again/graph_{n}.json").read_text())["F1"], float(d["score"][0])]
    out["graph scores, second and first program"] = far
    out["agrees"] = bool(out["agrees"] and max(abs(x - y) for x, y in far.values()) <= .002)
    (a.o / "again.json").write_text(json.dumps(out, indent=1))
    print("SECOND PROGRAM", "AGREES" if out["agrees"] else "DIFFERS", json.dumps(far), flush=True)


SKIP = ("corrected", "word", "star", "real difference", "found 4", "stands")  # words, and numbers that depend on how many networks there are


def apart(x, y, at=""):
    """{place: distance} of every number in x and y, which must have the same shape."""
    if isinstance(x, dict):
        if set(x) != set(y):
            raise SystemExit(f"other contents at {at}")
        return {k: v for key in x if not any(w in str(key) for w in SKIP) for k, v in apart(x[key], y[key], f"{at}/{key}").items()}
    if isinstance(x, list):
        if len(x) != len(y):
            raise SystemExit(f"another length at {at}")
        return {k: v for i, (u, w) in enumerate(zip(x, y)) for k, v in apart(u, w, f"{at}/{i}").items()}
    return {} if isinstance(x, (str, bool, type(None))) else {at: abs(x - y)}


def before(a):
    """Gate 3: g made again against stage 482's group results."""
    g, gaps, far = NAMES["g"], [f"{NAMES['g']} - {n}" for n in ("contrastive", "autoencoder")], {}
    x, y = (json.loads(f.read_text()) for f in (a.o / "result.json", a.known / "result.json"))
    far |= apart(x["graph"]["sets"][g], y["graph"]["sets"][g], "graph")
    for p in gaps:
        far |= apart(x["graph"]["gaps"][p], y["graph"]["gaps"][p], f"graph gap {p}")
    for t in y["read"]:
        if "settings" not in t:
            far |= apart(x["read"][t][g], y["read"][t][g], f"read {t}")
    for t in y["read gaps"]:
        if "both" not in t:
            for p in gaps:
                far |= apart(x["read gaps"][t][p], y["read gaps"][t][p], f"read gap {t} {p}")
    for part in ("links", "nodes"):
        for t in y[part]:
            far |= apart(x[part][t][g], y[part][t][g], f"{part} {t}")
    x, y = (json.loads(f.read_text()) for f in (a.o / "brain/result.json", a.known / "brain_result.json"))
    for t in y["known"]:
        for w in ("link", "false", "left"):
            far |= apart(x["known"][t][w]["g"], y["known"][t][w]["g"], f"known {t} {w}")
        for p in ("g - c", "g - e"):
            far |= apart(x["known"][t]["gaps"][p], y["known"][t]["gaps"][p], f"known gap {t} {p}")
    for t in y["graphs"]:
        for w in ("share of repeats", "all people", "brain links", "pairs"):
            far |= apart(x["graphs"][t][w]["g"], y["graphs"][t][w]["g"], f"{t} {w}")
        for p in ("g - c", "g - e"):
            far |= apart(x["graphs"][t]["gaps"][p], y["graphs"][t]["gaps"][p], f"{t} gap {p}")
    out = {"numbers compared": len(far), "largest distance": max(far.values()), "where": max(far, key=far.get), "ok": bool(max(far.values()) <= 1e-6 and len(far) > 1000)}
    (a.o / "before.json").write_text(json.dumps(out, indent=1))
    print("AGAINST STAGE 482", json.dumps(out), flush=True)


if __name__ == "__main__":
    q = argparse.ArgumentParser()
    q.add_argument("what", choices=("answers", "codes", "links", "graph", "nodes", "compare", "before"))
    q.add_argument("o", type=Path)
    q.add_argument("--adni", type=Path, required=True)
    q.add_argument("--name")
    q.add_argument("--weights", type=Path)
    q.add_argument("--known", type=Path)
    q.add_argument("--jobs", type=int, default=7)
    a = q.parse_args()
    {"answers": answers, "codes": codes, "links": R.links, "graph": graph, "nodes": nodes, "compare": compare, "before": before}[a.what](a)
