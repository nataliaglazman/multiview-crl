"""Stage 433, gate 6: the main marker numbers counted again. Nothing of bio433.py or of the project's readers and loaders is used: the tables are read here with csv, the people and folds are
worked out here, the reader is written out again, and the link test shuffles in another way (Freedman and Lane). Group numbers only.

  python again433.py count O --adni A --name q42        # one network's R2 of the five markers, both scans
  python again433.py links O --adni A
  python again433.py compare O                          # again.json; needs result.json
"""
import argparse
import csv
import json
import math
import os
from collections import Counter, defaultdict
from datetime import date, datetime
from pathlib import Path

import numpy as np

FILES = {"c": "stage333/exports/adni_n4_96_codebatch_predict0_c512_20k_j1p5_aeenc_scanonly_s{}_step20000.npz", "e": "stage344/exports/adni_n4_96_codebatch_predict0_c512_20k_j1p5_aerecon_scanonly_s{}_step20000.npz",
         "q": "stage418p/exports/adni_n4_96_codebatch_predict0_aimlocal418_small256w0_c512_20k_j1p5_aeenc_scanonly_s{}_step20000.npz", "r": "stage418p/exports/adni_n4_96_codebatch_predict0_aimlocal418_small256w0_c512_20k_j1p5_aerecon_scanonly_s{}_step20000.npz",
         "a": "stage420/exports/adni_n4_96_codebatch_predict0_own256w4_c512_20k_j1p5_aeenc_scanonly_s{}_step20000.npz", "b": "stage420/exports/adni_n4_96_codebatch_predict0_own256share_c512_20k_j1p5_aerecon_scanonly_s{}_step20000.npz",
         "w": "stage415/exports/adni_n4_96_codebatch_predict0_small256w4_c512_20k_j1p5_aeenc_scanonly_s{}_step20000.npz"}
NAMES = {"c": "contrastive", "e": "autoencoder", "q": "contrastive + fine detail", "r": "autoencoder + fine detail", "a": "contrastive + small matches, own scan", "b": "autoencoder + small matches, own scan", "w": "contrastive + small matches, other scan"}
SEEDS, PAIRS = (42, 1, 2), ("qr", "ab", "re", "be", "ce", "qc", "ac", "wc")
MARKERS = ("ptau217", "ab42_40", "nfl", "tau_ent", "tau_meta")


def table(path):
    with open(path, newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def day(text):
    text = (text or "").strip()
    for form in ("%Y-%m-%d", "%m/%d/%Y", "%Y/%m/%d", "%m/%d/%y", "%Y%m%d"):
        try:
            return datetime.strptime(text.split(" ")[0].split("T")[0], form).date()
        except ValueError:
            pass
    return None


def stem(path):
    name = path.replace("\\", "/").split("/")[-1]
    name = name.split(".nii")[0]
    for tail in ("_brain_stripped", "_brain"):
        if name.endswith(tail):
            return name[:-len(tail)]
    return name


def value(text, log=True):
    try:
        v = float(text)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(v) or v <= 0:
        return None
    return math.log(v) if log else v


def cohort(A, any_people=False):
    """{marker: (rows in the bank, values)}, age and sex by row, and the number of training people."""
    with np.load(A / FILES["c"].format(42)) as d:
        ids = np.concatenate([d["ids_train"], d["ids_val"], d["ids_test"]]).astype(str)
        n_train = len(d["ids_train"])
    scans, person = {r["subject"]: r for r in table(A / "stage105/anchors.csv")}, defaultdict(dict)
    for r in table(A / "stage112b/demographics.csv"):
        p = person[r["PTID"]]
        if r["PTGENDER"] in ("1", "2"):
            p["male"] = float(r["PTGENDER"] == "1")
        b = r["PTDOB"].strip().split("/")
        if len(b) == 2 and b[0].isdigit() and b[1].isdigit():
            p["born"] = date(int(b[1]), int(b[0]), 15)
        try:
            if float(r["PTEDUCAT"]) >= 0:
                p["school"] = True
        except ValueError:
            pass
    for r in table(A / "stage112b/apoe.csv"):
        g = r["GENOTYPE"].strip().split("/")
        if len(g) == 2 and set(g) <= {"2", "3", "4"}:
            person[r["PTID"]]["apoe"] = True
    when = {}
    for m in table(A / "bank_n4_96/manifest.csv"):
        s = scans.get(m["subject"])
        if m.get("excluded", "0") in ("0", "") and s and s["t1_date"] and s["pair_gap_days"] != "" and stem(s["t1_file"]) == stem(m["t1_file"]) and stem(s["flair_file"]) == stem(m["flair_file"]):
            if int(float(s["pair_gap_days"])) <= 30 and set(person[m["subject"]]) == {"male", "born", "school", "apoe"}:
                when[m["subject"]] = day(s["t1_date"])
    found = {m: {} for m in MARKERS}

    def offer(marker, s, d, v):
        if v is not None and d is not None and s in when:
            gap = abs((d - when[s]).days)
            if gap <= 365 and (s not in found[marker] or gap < found[marker][s][0]):
                found[marker][s] = gap, v

    for r in table(A / "stage115/upenn_plasma.csv"):
        s, d = r["PTID"].strip(), day(r["EXAMDATE"])
        offer("ptau217", s, d, value(r["pT217_F"]))
        offer("ab42_40", s, d, value(r["AB42_AB40_F"], False))
        offer("nfl", s, d, value(r["NfL_Q"]))
    for r in table(A / "stage146/tables/tau_pet.csv"):
        if r["TRACER"].strip() == "FTP" and r["qc_flag"].strip() == "2":
            for m, c in (("tau_ent", "CTX_ENTORHINAL_SUVR"), ("tau_meta", "META_TEMPORAL_SUVR")):
                offer(m, r["PTID"].strip(), day(r["SCANDATE"]), value(r[c]))
    out = {}
    for m in MARKERS:
        rows = np.array([i for i, s in enumerate(ids) if s in found[m]])
        out[m] = rows, np.array([found[m][s][1] for s in ids[rows]])
    z = {i: ((when[s] - person[s]["born"]).days / 365.25, person[s]["male"]) for i, s in enumerate(ids) if s in when}
    return out, z, n_train


def scores(v):
    """Ranks (ties share their mean rank) as normal scores, mean 0 and spread 1."""
    from statistics import NormalDist

    place = {x: (np.sum(v < x) + (np.sum(v == x) + 1) / 2) for x in set(v.tolist())}
    x = np.array([NormalDist().inv_cdf((place[a] - .5) / len(v)) for a in v.tolist()])
    return (x - x.mean()) / x.std()


def code_of(A, name):
    with np.load(A / FILES[name[0]].format(name[1:])) as d:
        x = np.concatenate([d["code_train"], d["code_val"], d["code_test"]], axis=1).astype(float)
    return np.concatenate([x[0], x[1]], axis=1)


def reader(x, y, new):
    """Ridge on the scaled numbers, then a Gaussian kernel on what is left, each setting by leaving one person out."""
    mean, sd = x.mean(0), x.std(0) + 1e-12
    x, new, n, d, middle = (x - mean) / sd, (new - mean) / sd, len(x), x.shape[1], y.mean()
    u, s, vt = np.linalg.svd(x, full_matrices=False)
    on = s > s[0] * 1e-7
    u, s, vt, t, best = u[:, on], s[on], vt[on], y - middle, None
    for lam in np.logspace(-3, 5, 17):
        g = s**2 / (s**2 + lam)
        e = np.sum(((t - u @ (g * (u.T @ t))) / (1 - 1 / n - u**2 @ g)) ** 2)
        if best is None or e < best[0]:
            best = e, lam
    beta = vt.T @ (s / (s**2 + best[1]) * (u.T @ t))
    out, rest = middle + new @ beta, t - x @ beta
    far = np.sum(x**2, 1)[:, None] + np.sum(x**2, 1) - 2 * x @ x.T
    away = np.sum(new**2, 1)[:, None] + np.sum(x**2, 1) - 2 * new @ x.T
    pick = None
    for width in (1 / 16, 1 / 8, 1 / 4, 1 / 2, 1, 2, 4):
        lam, v = np.linalg.eigh(np.exp(-width / d * np.maximum(far, 0)))
        lam = np.maximum(lam, 0)
        for alpha in (1e-3, 1e-2, 1e-1, 1, 10, 100):
            left = v**2 @ (alpha / (lam + alpha))
            e = np.sum((v @ (alpha / (lam + alpha) * (v.T @ rest)) / left) ** 2)
            if pick is None or e < pick[0]:
                pick = e, width, v @ ((v.T @ rest) / (lam + alpha))
    return out + np.exp(-pick[1] / d * np.maximum(away, 0)) @ pick[2]


def count(a):
    (a.o / "again").mkdir(exist_ok=True)
    found, _, n_train = cohort(a.adni)
    x, out = code_of(a.adni, a.name), {}
    for m, (rows, v) in found.items():
        y, guess = scores(v), np.zeros(len(v))
        for h in np.array_split(np.random.default_rng(141).permutation(len(v)), 5):
            fit = np.ones(len(v), bool)
            fit[h] = False
            guess[h] = reader(x[rows[fit]], y[fit], x[rows[h]])
        new = rows >= n_train
        out[m], out[f"{m} rows"] = np.stack([y[new], guess[new]]), rows[new]
        out[f"{m} n"] = len(v), int(new.sum())
    np.savez(a.o / f"again/{a.name}.npz", **out)
    print("AGAIN", a.name, flush=True)


def links(a):
    found, z, n_train = cohort(a.adni)
    rng, out = np.random.default_rng(99433), {}
    for m, (rows, v) in found.items():
        rows, v = rows[rows >= n_train], v[rows >= n_train]
        y, (age, male) = scores(v), np.array([z[r] for r in rows.tolist()]).T
        age = (age - age.mean()) / age.std()
        c = np.column_stack([np.ones(len(y)), age, age**2, male])
        out_of = np.eye(len(y)) - c @ np.linalg.inv(c.T @ c) @ c.T
        left = out_of @ y
        mixed = out_of @ np.column_stack([left, *(left[rng.permutation(len(y))] for _ in range(20000))])
        for k in FILES:
            alike = 0
            for s in SEEDS:
                x = code_of(a.adni, f"{k}{s}")[rows]
                x = out_of @ ((x - x.mean(0)) / x.std(0))
                alike = alike + x @ x.T
            t = (mixed * (alike @ mixed)).sum(0) / (mixed**2).sum(0)
            out[f"{k} {m}"] = float((1 + np.sum(t[1:] >= t[0] - 1e-9 * t[0])) / 20001)
    (a.o / "again").mkdir(exist_ok=True)
    (a.o / "again/links.json").write_text(json.dumps(out, indent=1))
    print("AGAIN LINKS", flush=True)


def compare(a):
    first, facts = json.loads((a.o / "result.json").read_text()), {}
    d = {f"{k}{s}": dict(np.load(a.o / f"again/{k}{s}.npz")) for k in FILES for s in SEEDS}
    r2 = lambda yq, w: 1 - w @ (yq[0] - yq[1]) ** 2 / (w @ yq[0] ** 2 - (w @ yq[0]) ** 2 / w.sum())  # noqa: E731
    title = next(t for t in first["read"] if t.startswith("reader fitted on everyone; the marker itself; both"))
    mine = {k: {m: float(np.mean([r2(d[f"{k}{s}"][m], np.ones(d[f"{k}{s}"][m].shape[1])) for s in SEEDS])) for m in MARKERS} for k in FILES}
    far = max(abs(mine[k][m] - first["read"][title][NAMES[k]][m][0]) for k in FILES for m in MARKERS)
    everyone = np.unique(np.concatenate([d["c42"][f"{m} rows"] for m in MARKERS]))
    rng, draws = np.random.default_rng(7), {p: [] for p in PAIRS}
    for _ in range(5000):
        w = np.zeros(everyone.max() + 1)
        np.add.at(w, rng.choice(everyone, len(everyone)), 1)
        pick = rng.choice(SEEDS, 3)
        mean = {k: np.mean([r2(d[f"{k}{s}"][m], w[d[f"{k}{s}"][f"{m} rows"]]) for s in pick for m in MARKERS]) for k in FILES}
        for p in PAIRS:
            draws[p].append(mean[p[0]] - mean[p[1]])
    words, theirs = {}, first["read gaps"]["all; raw; side"]
    for p in PAIRS:
        gap, (lo, hi) = float(np.mean([mine[p[0]][m] - mine[p[1]][m] for m in MARKERS])), np.percentile(draws[p], [2.5, 97.5])
        words[p] = "REAL DIFFERENCE" if abs(gap) >= .02 and lo * hi > 0 else "NO DIFFERENCE THAT COUNTS" if lo > -.02 and hi < .02 else "CAN'T TELL"
        there = theirs[f"{NAMES[p[0]]} - {NAMES[p[1]]}"]["mean of the five"]
        facts[p] = {"gap": [gap, float(lo), float(hi)], "word": words[p], "first program": [there["gap"], there["word"]]}
        near = min(abs(abs(v) - e) for v in (*facts[p]["gap"][1:], *there["gap"][1:]) for e in (0, .02)) <= .003  # an interval's end this near a line can fall on either side by the luck of the draws
        facts[p]["stands"] = words[p] if words[p] == there["word"] else "CAN'T TELL" if near else "THE PROGRAMS DISAGREE"
    link, there = json.loads((a.o / "again/links.json").read_text()), first["links"]["base, new, side"]
    keys = sorted(link, key=link.get)
    fixed, top = {}, 0.0
    for i, k in enumerate(keys):
        top = max(top, min(1.0, (len(keys) - i) * link[k]))
        fixed[k] = top
    odd = [k for k in keys if (fixed[k] < .05) != (there[NAMES[k[0]]][k[2:]]["corrected"] < .05) and abs(fixed[k] - .05) > .01 and abs(there[NAMES[k[0]]][k[2:]]["corrected"] - .05) > .01]
    counts = {m: [int(x) for x in d["c42"][f"{m} n"]] for m in MARKERS}
    same = all([v[0], v[2]] == counts[m] for m, v in first["people"]["all, trained on, unseen"].items())
    ok = far <= .002 and same and not odd and all(f["stands"] != "THE PROGRAMS DISAGREE" for f in facts.values())
    out = {"agrees": bool(ok), "largest distance of an R2": far, "same numbers of people": same, "gaps": facts, "links that differ": odd, "largest distance of a p value": max(abs(link[k] - there[NAMES[k[0]]][k[2:]]["p"]) for k in keys)}
    (a.o / "again.json").write_text(json.dumps(out, indent=1))
    print("COMPARED", json.dumps(out), flush=True)


if __name__ == "__main__":
    q = argparse.ArgumentParser()
    q.add_argument("what", choices=("count", "links", "compare"))
    q.add_argument("o", type=Path)
    q.add_argument("--adni", type=Path)
    q.add_argument("--name")
    a = q.parse_args()
    {"count": count, "links": links, "compare": compare}[a.what](a)
