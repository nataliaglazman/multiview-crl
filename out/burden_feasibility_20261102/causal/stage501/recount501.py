"""Stage 501 worked out a second time, from the text of RULES.md (gate 5). Written before any number of the formula on a repeat scan existed. Shares no code with steady501.py or with stages 476, 484 and 486.
  python recount501.py [JOBS]     after "steady501.py run", and only with frozen rules -> recount.txt
Lab PC, processors only. Codes stay in memory."""
import csv
import functools
import json
import os
import subprocess
import sys
from itertools import combinations, product
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d

HERE = Path(__file__).resolve().parent
W, D = Path(os.environ.get("S501", "/data/natalia")), Path(os.environ.get("S439", "/data/natalia/stage439"))
TYPES, SCALED = ("t1", "flair"), ("standard", "raw", "cohort")
COPIES = {"42": "stage486/aligned_42.pt", "1": "stage491/aligned_1.pt", "2": "stage491/aligned_2.pt"}
LINE = {"scanner": .01, "motion": .014, "repeat": .004, "less_motion": .008}
CLOSE, CLOSE_GROUPS = .0005, .003


def stop_unless_frozen():
    listed = (HERE / "frozen.sha256").read_text() if (HERE / "frozen.sha256").exists() else ""
    if not (HERE / "frozen_at.txt").exists() or not all(x in listed for x in ("RULES.md", "steady501.py", "recount501.py")):
        raise SystemExit("REFUSED: not frozen")
    if subprocess.run(["sha256sum", "--quiet", "-c", "frozen.sha256"], cwd=HERE).returncode or "(blank: to be" in (HERE / "RULES.md").read_text():
        raise SystemExit("REFUSED: not what was frozen")


# --- which scans belong together ----------------------------------------------------------------------------------------


def listed():
    """{scan type: [(set, person, condition, visit), file]}, in the order of the list of public scans."""
    out = {t: [] for t in TYPES}
    for r in csv.DictReader(open(D / "scans.csv")):
        key = (r["set"], r["subject"], r["condition"], r["repeat"])
        file = D / "prep" / ("_".join((*key, r["view"])) + ".npz")
        if file.exists():
            out[r["view"]].append((key, file))
    return out


def together(keys):
    """{condition: (scans of each volunteer, sets of scans of different volunteers taken alike)}."""
    at = {k: i for i, k in enumerate(keys)}
    first = {}
    for s, who, scanner, visit in keys:
        if s == "A" and visit == "1":
            first.setdefault(who, []).append(scanner)
    alike = {q: [at["A", w, q, "1"] for w in sorted(first) if q in first[w]] for q in {q for v in first.values() for q in v}}
    again = sorted({(who, q) for s, who, q, visit in keys if s == "A" and visit != "1"})
    out = {"scanner": ([[at["A", w, q, "1"] for q in sorted(first[w])] for w in sorted(first)], list(alike.values())),
           "repeat": ([[at["A", w, q, str(i)] for i in range(1, 7)] for w, q in again], list(alike.values()))}
    for name, how in (("motion", "headmotion2"), ("less_motion", "headmotion1")):
        both = sorted(w for s, w, c, _ in keys if s == "B" and c == how and ("B", w, "standard", "1") in at)
        if both:
            out[name] = [[at["B", w, "standard", "1"], at["B", w, how, "1"]] for w in both], [[at["B", w, "standard", "1"] for w in both]]
    return out


# --- the numbers of a scan ------------------------------------------------------------------------------------------------


@functools.lru_cache(None)
def turn(k):
    return np.linalg.qr(np.random.default_rng(398).standard_normal((k, k)))[0]


class Formula:
    """Twelve random 3 x 3 x 3 filters at three spacings, sign dropped, and the brightness, all averaged nearby (2.5 voxels) inside the brain and read at every second voxel; then the file's fixed sums."""

    def __init__(self, t, path=None):
        v = TYPES.index(t)
        with np.load(path or W / "stage501/asked_B.npz") as d:
            self.shape = tuple(int(i) for i in d[f"shape_{v}"])
            self.filters, self.average, self.spread, self.middle, self.matrix = (d[f"{k}_{v}"] for k in ("filters", "average", "spread", "middle", "matrix"))
            brain = np.zeros(int(np.prod(self.shape)), bool)
            brain[d[f"brain_{v}"]] = True
        self.brain = brain.reshape(self.shape)
        self.places, wide = self.brain[::2, ::2, ::2], np.pad(self.brain, 3)
        self.at = np.flatnonzero(wide)   # the brain's voxels in a scan with three voxels of 0 around it
        self.steps = [(i - 1) * wide.shape[1] * wide.shape[2] + (j - 1) * wide.shape[2] + k - 1 for i, j, k in product(range(3), repeat=3)]
        self.share = 1.0
        self.share = self.near(np.ones(self.shape, np.float32))

    def near(self, y):
        y = np.where(self.brain, y, 0).astype(np.float32)
        for axis in (2, 1, 0):   # the last first: a third of the time
            y = gaussian_filter1d(y, 2.5, axis=axis, mode="constant")[tuple(slice(None, None, 2 if a == axis else 1) for a in range(3))]
        return y[self.places] / self.share

    def raw(self, x):
        v, out = np.where(self.brain, x, 0).astype(np.float32), []
        for four, (gap, blur) in enumerate(((1, 0), (2, .7), (3, 1.4))):
            u = v
            for axis in range(3 if blur else 0):
                u = gaussian_filter1d(u, blur, axis=axis, mode="constant")
            u = np.pad(u, 3).ravel()
            beside = np.stack([u[self.at - gap * step] for step in self.steps])   # a convolution: a weight one step after the middle looks one gap before the voxel
            for y in np.abs(self.filters[4 * four:4 * four + 4].reshape(4, 27) @ beside):
                full = np.zeros(self.shape, np.float32)
                full[self.brain] = y
                out.append(self.near(full))
        return np.concatenate([*out, self.near(v)])

    def __call__(self, scans):
        x = np.stack([self.raw(s) for s in scans])
        x = np.clip((x - self.average) / self.spread, -5, 5) - self.middle
        return (x.astype(np.float32) @ self.matrix).astype(np.float64) @ turn(self.matrix.shape[1])


@functools.lru_cache(None)
def network(file, t):
    import torch
    from torch.nn import functional as F

    state, pre = torch.load(file, map_location="cpu", weights_only=True)["model"], {"t1": "encoder.net.", "flair": "encoder_v1.net."}[t]
    w = {k[len(pre):]: v for k, v in state.items() if k.startswith(pre)}

    def code(scans):
        with torch.no_grad():
            x = torch.from_numpy(np.stack(scans))[:, None]
            for i in (0, 2, 4, 6):
                x = F.gelu(F.conv3d(x, w[f"{i}.weight"], w[f"{i}.bias"], stride=2, padding=1))
            return (x.reshape(len(x), -1) @ w["9.weight"].T + w["9.bias"]).numpy().astype(np.float64)

    return code


def some(what, t, kind, start, step=8):
    """The numbers of a few scans: with the formula, or the codes of the usual network and of the three copies."""
    if kind == "public":
        scans = [np.load(f)["x"].astype(np.float32) for _, f in listed()[t][start:start + step]]
    else:
        p, have = np.load(D / "local/people.npz"), {int(r): i for i, r in enumerate(np.load(D / "local/scan_rows.npy"))}
        rows = [have[int(r)] for r, h in zip(p["rows"], p["held"]) if bool(h) == (kind == "held")][start:start + step]
        bank = np.load(D / f"local/scan_{t}.npy", mmap_mode="r")
        scans = [np.asarray(bank[i], np.float32) for i in rows]
    if what == "formula":
        return ready(t)(scans)
    files = {"usual": D / "nets/contrastive_42.pt", **{s: W / f for s, f in COPIES.items()}}
    return {n: network(f, t)(scans) for n, f in files.items() if n != "usual" or kind != "train"}


@functools.lru_cache(2)
def ready(t):
    return Formula(t)


def all_numbers(jobs):
    """{"usual", "formula", "code 42", ..., "answers 42", ...: {scan type: (the 272, the public scans)}}"""
    import torch
    from joblib import Parallel, delayed

    import recount501 as me

    held = np.load(D / "local/people.npz")["held"].astype(bool)
    size = lambda t, kind: {"held": int(held.sum()), "train": int((~held).sum())}.get(kind) or len(listed()[t])
    tasks = [(w, t, k, i) for w, kinds in (("formula", ("held", "public")), ("networks", ("held", "public", "train"))) for t in TYPES for k in kinds for i in range(0, size(t, k), 8)]
    for t in TYPES:
        me.ready(t)   # read once, before the helpers start
    done = dict(zip(tasks, Parallel(n_jobs=jobs, backend="multiprocessing")(delayed(me.some)(*q) for q in tasks)))
    got = lambda w, t, k, n=None: np.concatenate([done[q] if n is None else done[q][n] for q in tasks if q[:3] == (w, t, k)])
    out = {"formula": {t: (got("formula", t, "held"), got("formula", t, "public")) for t in TYPES}, "usual": {t: (got("networks", t, "held", "usual"), got("networks", t, "public", "usual")) for t in TYPES}}
    for s, f in COPIES.items():
        layer = torch.load(W / f, map_location="cpu", weights_only=True)["small"]
        w, b = layer["say.0.weight"].double().numpy(), layer["say.0.bias"].double().numpy()
        for t in TYPES:
            train = got("networks", t, "train", s)
            middle, size_ = train.mean(0), np.sqrt(((train - train.mean(0)) ** 2).sum(0) / (len(train) - 1)) + 1e-6
            both = got("networks", t, "held", s), got("networks", t, "public", s)
            out.setdefault(f"code {s}", {})[t] = both
            out.setdefault(f"answers {s}", {})[t] = tuple((((x - middle) / size_) @ w.T + b) @ turn(len(w)) for x in both)
    return out


# --- how far, and the words -------------------------------------------------------------------------------------------------


def how_far(x, groups):
    """x: {scan type: (the 272, the public scans)}. {condition: {scaling: a number a volunteer}}, the mean of the scan types that the condition has."""
    out = {}
    for t, (people, scans) in x.items():
        size = ((people - people.mean(0)) ** 2).mean(0)
        for c, (own, alike) in groups[t].items():
            d = np.array([np.mean([(scans[i] - scans[j]) ** 2 for i, j in combinations(q, 2)], 0) for q in own])   # volunteers x numbers
            others = np.mean([(scans[q].var(0, ddof=1) / size).mean() for q in alike])
            each = {"standard": (d / size).mean(1) / 2, "raw": d.sum(1) / size.sum() / 2, "cohort": (d / size).mean(1) / 2 / others}
            for k in SCALED:
                out.setdefault(c, {}).setdefault(k, []).append(each[k])
    return {c: {k: np.mean(v, 0) for k, v in q.items()} for c, q in out.items()}


def groups_of_numbers(x, groups, c):
    """Before the turn, the strongest shared pattern first: movement over the distance between people, in four groups of numbers."""
    got = []
    for t, (people, scans) in x.items():
        if c in groups[t]:
            back = turn(people.shape[1]).T
            q, z = people @ back, scans @ back
            got.append(np.mean([z[i].var(0, ddof=1) for i in groups[t][c][0]], 0) / q.var(0))
    return [float(np.mean(got, 0)[a:b].mean()) for a, b in ((0, 10), (10, 50), (50, 150), (150, 292))]


def between(d):
    n = len(d)
    w = np.random.default_rng([484, n]).multinomial(n, np.full(n, 1 / n), 5000)
    return [float(d.mean()), *(float(q) for q in np.percentile(w @ d / n, [2.5, 97.5]))]


def say(c, main, raw, cohort, own_raw, own_cohort, copies):
    """The word for one condition: main = [value, low, high]; the other values are single numbers."""
    v, lo, hi = main
    if -LINE[c] <= lo and hi <= LINE[c] and all(-LINE[c] <= x <= LINE[c] for x in copies) and abs(raw) <= own_raw / 10 and abs(cohort) <= own_cohort / 10:
        return "AS STEADY"
    if v <= -LINE[c] and hi < 0 and raw < 0 and cohort < 0 and max(copies) < 0:
        return "LOWER"
    if v >= LINE[c] and lo > 0 and raw > 0 and cohort > 0 and min(copies) > 0:
        return "HIGHER"
    return "UNRESOLVED"


def final(a, b):
    n = lambda w: (a, b).count(w)
    if n("LOWER") == 1 and n("HIGHER") == 1:
        return "MIXED"
    for w, full in (("LOWER", "THE NETWORK IS STEADIER"), ("HIGHER", "THE FORMULA IS STEADIER")):
        if n(w):
            return full if n(w) == 2 else full + " IN PART"
    return "THE FORMULA IS AS STEADY" if n("AS STEADY") == 2 else "CAN'T TELL"


def count(x, groups):
    """Everything that is compared, from the numbers of all scans."""
    far = {n: how_far(q, groups) for n, q in x.items()}
    copies = [far[f"answers {s}"] for s in COPIES]
    conditions = {}
    for c in LINE:
        mean = {k: np.mean([f[c][k] for f in copies], 0) for k in SCALED}
        d = {k: between(mean[k] - far["formula"][c][k]) for k in SCALED}
        each = [float(f[c]["standard"].mean() - far["formula"][c]["standard"].mean()) for f in copies]
        conditions[c] = {**d, "each copy": each, "word": say(c, d["standard"], d["raw"][0], d["cohort"][0], mean["raw"].mean(), mean["cohort"].mean(), each)}
    own = {n.split()[0]: {c: {k: [float(far[m][c][k].mean()) for m in far if m.split()[0] == n.split()[0]] for k in SCALED} for c in LINE} for n in far}
    parts = {n: {c: np.mean([groups_of_numbers(x[m], groups, c) for m in x if m.split()[0] == n], 0).tolist() for c in ("scanner", "motion")} for n in ("answers", "formula")}
    return {"own": own, "conditions": conditions, "overall": final(conditions["scanner"]["word"], conditions["motion"]["word"]), "groups": parts}


def compare(mine, theirs):
    """(largest distance, largest distance in the groups of numbers, whether every word is the same)"""
    far = [abs(a - b) for n in mine["own"] for c in LINE for k in SCALED for a, b in zip(mine["own"][n][c][k], theirs["own"][n][c][k], strict=True)]
    pair = theirs["answers minus formula"]
    far += [abs(a - b) for c in LINE for k in (*SCALED, "each copy") for a, b in zip(mine["conditions"][c][k], pair[c][k], strict=True)]
    parts = [abs(a - b) for n in mine["groups"] for c in mine["groups"][n] for a, b in zip(mine["groups"][n][c], theirs["by number"][n]["moves"][c].values(), strict=True)]
    words = all(mine["conditions"][c]["word"] == pair[c]["word"] for c in LINE) and mine["overall"] == pair["overall"]
    return max(far), max(parts), words


def main(jobs):
    stop_unless_frozen()
    groups = {t: together([k for k, _ in q]) for t, q in listed().items()}
    mine = count(all_numbers(jobs), groups)
    far, parts, words = compare(mine, json.loads((HERE / "steady.json").read_text()))
    good = far <= CLOSE and parts <= CLOSE_GROUPS and words
    lines = [f"{c}: {q['word']}, {q['standard'][0]:+.4f} [{q['standard'][1]:+.4f}, {q['standard'][2]:+.4f}]" for c, q in mine["conditions"].items()]
    lines += [f"overall: {mine['overall']}", f"largest distance {far:.1e} (groups of numbers {parts:.1e}); " + ("the same words" if words else "OTHER WORDS"), "RECOUNT AGREES" if good else "RECOUNT DISAGREES"]
    (HERE / "recount.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines), flush=True)
    return 0 if good else 1


if __name__ == "__main__":
    import recount501 as me

    sys.exit(me.main(int((sys.argv[1:] or [5])[0])))
