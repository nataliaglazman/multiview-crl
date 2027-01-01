"""Stage 377 (rules in causal/stage377/NOTES.md, written before this code or any result): the part of the region contrastive code (F16, stage 330) that the region
autoencoder's (stage 352) does not predict: which measures need it, in which regions it sits, and whether both scan types show it. Saved codes, no training; group results only.

  python extra377.py madeup [WORLD ...]                           # the made-up check (gate 3)
  python extra377.py list                                         # the codes to read, one a line
  python extra377.py read OUT_DIR CODE --adni DIR INPUT_FLAGS     # cluster: one code's reads
  python extra377.py structure OUT.json --adni DIR                # cluster: questions 3 (without labels) and 4
  python extra377.py join OUT.json --parts DIR                    # cluster
  python extra377.py rules score.json --ref330 J --ref294 J --homes J --out DIR   # PC
"""
import argparse
import csv
import json
import math
import re
import time
from itertools import permutations
from pathlib import Path

import numpy as np

FILES = {"R": "stage330/joined/F16_s42.npz", "R1": "stage330/joined/F16_s1.npz", "R2": "stage330/joined/F16_s2.npz", "A": "stage352/joined/Ap_s42.npz"}
REGIONS, UNITS = 16, 32
VIEWS = ("T1", "FLAIR")
WHOLE = ("R", "A", "S", "U", "MS", "MU")  # MS, MU: the mirror (what R predicts of A, and the rest)
PUT = tuple(f"S+g{g:02d}" for g in range(REGIONS))
CODES = WHOLE + PUT
FIXED = ("adas13", "faq", "cdrsb", "mmse", "moca", "ravlt_immediate", "wmh_ucd", "md", "tau_meta_temporal", "tau_entorhinal", "centiloid", "ptau217", "age")
SETS = ("FreeSurfer whole", "FreeSurfer own parts")
GAP, ALONE, LEVEL = 0.03, 0.05, 0.05
WORLDS = {1: (3, 7), 2: (3, 7), 3: (), 4: ()}  # made-up worlds: the regions that hold a planted extra
SUBJECT_ID = re.compile(r"[0-9]{3}_S_[0-9]{3,5}")


def load(adni):
    import adni_anchors as A

    reps, ids = A.representations({k: str(Path(adni) / f) for k, f in FILES.items()}, {}, [], None)
    codes = {k: np.stack([np.concatenate([np.asarray(r[3][v], float), np.asarray(r[4][v], float)]) for v in range(2)]) for k, r in reps.items()}
    assert all(x.shape == (2, 1552, REGIONS * UNITS) for x in codes.values()) and (len(ids[0]), len(ids[1])) == (1121, 431), "another shape"
    return codes, ids


def split(target, source, n_train):
    """S and U, each (views, people, units), the largest |S + U - z| and S's R2 on new people per view."""
    import core294 as C

    folds = C.folds_of(target.shape[1])
    assert C.check_folds(folds, target.shape[1])
    got = [C.one_part(target[v], source[v], n_train, folds, C.ridge_grid()) for v in range(2)]
    return np.stack([g[1] for g in got]), np.stack([g[2] for g in got]), max(g[3]["gate_p"] for g in got), [g[3]["r2_held"] for g in got]


def build(codes, code, n_train):
    """One of CODES as (views, people, units)."""
    if code in ("R", "A"):
        return codes[code], 0.0, None
    a, b = ("A", "R") if code[0] == "M" else ("R", "A")
    s, u, miss, r2 = split(codes[a], codes[b], n_train)
    if code in ("S", "MS"):
        return s, miss, r2
    if code in ("U", "MU"):
        return u, miss, r2
    g, units = int(code[3:]), s.shape[2] // REGIONS
    x = s.copy()
    x[:, :, g * units : (g + 1) * units] += u[:, :, g * units : (g + 1) * units]
    return x, miss, r2


def read_one(x, n_train, rows, y, cov, seed):
    """R2 on new people a feature (views averaged), its resamples (1000, features), each view's R2, the new people."""
    import core281 as C
    import score305 as P

    rep = {"x": ("code", x.shape[2], None, x[:, :n_train], x[:, n_train:])}
    res = C.read_group(rep, rows, n_train, y, P.predict_blocks(x.shape[2] // REGIONS), cov=cov, labels=["x"], boot_seed=seed)
    return C.code_stats(res, ["x"])[0], C.code_boot(res, ["x"]), np.array([res["r2h"]["x"][v]["kernel"] for v in VIEWS]), res["held"]


def targets(a, ids, short):
    """(table, rows, y, cov, names, families, resample seed) for each group of people: stage 294's."""
    import adni_anchors as A
    import core281 as C
    import new_labels as NL
    import own_parts as O
    import score281 as S1
    import shared_measures as SM
    import swap_tests as SW
    import width as W

    values, near, _ = A.load_anchors(a.anchors, manifest=a.manifest)
    raw, cols, _ = SM.raw_measures(a.anchors, a.freesurfer)
    names, rows_tr, rows_he, x_tr, x_he, _, _ = O.table(raw, cols, ids[0], ids[1], {s for s in values if s in near})
    n = len(ids[0])
    rows = np.concatenate([rows_tr, n + rows_he])
    for k, key in ((0, "whole"), (W.RULE_K, "own")):
        y_tr, y_he, _, _ = O.own(x_tr, x_he, k)
        yield key, rows, np.vstack([y_tr, y_he]), None, list(names), [f"FreeSurfer {key}"] * len(names), C.BOOT_SEED_FS
    people = np.concatenate(ids).astype(str)
    values, family, tracer, _ = S1.clinical_labels(a, people, list(ids[0].astype(str)))
    acq = SW.acquisition_table(a.manifest, a.anchors, people)
    assert set(FIXED) <= set(family), "a fixed label is missing"
    for rows, needs, ts in S1.groups_of(values, people, acq, sorted(family)):
        ts = [t for t in ts if t in FIXED] if short else ts
        if not ts or len(rows) < C.MIN_PEOPLE or (rows >= n).sum() < C.MIN_HELD:
            continue
        y = np.array([[values[s][t] for t in ts] for s in people[rows]], float)
        cov = np.array([acq[s] for s in people[rows]], float)
        if needs:
            cov = np.column_stack([cov, [NL.tracer_onehot(tracer, s) for s in people[rows]]])
        yield "clinical", rows, y, cov, ts, [family[t] for t in ts], C.BOOT_SEED


def read_cmd(a):
    codes, ids = load(a.adni)
    x, miss, r2 = build(codes, a.code, len(ids[0]))
    out, boots, t0 = {"code": a.code, "miss": miss, "split_r2": r2, "features": []}, [], time.time()
    for key, rows, y, cov, names, fams, seed in targets(a, ids, a.code in PUT):
        point, boot, views, held = read_one(x, len(ids[0]), rows, y, cov, seed)
        out["features"] += [{"table": key, "name": m, "family": f, "n": len(rows), "held": held, "r": float(p), "views": [float(q) for q in w]} for m, f, p, w in zip(names, fams, point, views.T)]
        boots.append(boot)
        print(f"{a.code} {key}: {len(names)} on {len(rows)} people, mean {point.mean():.4f}, {time.time() - t0:.0f} s", flush=True)
    new = Path(a.out, f"new_{a.code}.npy")
    np.save(new, np.concatenate(boots, 1))
    new.rename(Path(a.out, f"{a.code}.npy"))
    Path(a.out, f"{a.code}.json").write_text(json.dumps(out))
    print("READ", a.code, flush=True)


# --- without labels ----------------------------------------------------------------------------------------------------


def ends(x):
    return [float(x[0]), *(float(q) for q in np.percentile(x[1:], [2.5, 97.5]))]


def structure(codes, n_train, draws=1000):
    import code_to_code as T
    import core294 as C
    import score291 as D

    n = codes["R"].shape[1]
    new, folds, units = np.arange(n_train, n), C.folds_of(n), codes["R"].shape[2] // REGIONS
    idx = np.random.default_rng(377).integers(len(new), size=(draws, len(new)))
    counts = np.stack([np.bincount(r, minlength=len(new)) for r in idx]).astype(float)

    def score(y, p):
        return np.r_[T.pooled(y, p), T.boot_pooled(y, p, counts)]

    def block(x, g):
        return x[:, g * units : (g + 1) * units]

    got = {}
    for s in ("R1", "R2", "A"):  # question 3
        for v in range(2):
            z, p, _, _ = C.one_part(codes["R"][v], codes[s][v], n_train, folds, C.ridge_grid())
            got[s, v] = np.stack([score(block(z, g)[new], block(p, g)[new]) for g in range(REGIONS)] + [score(z[new], p[new])])
    own = np.mean([got[s, v] for s in ("R1", "R2") for v in range(2)], 0)
    other = np.mean([got["A", v] for v in range(2)], 0)
    out = {"own": [ends(x) for x in own], "other": [ends(x) for x in other], "gap": [ends(x) for x in own - other],
           "gap_run": {s: [ends(x) for x in np.mean([got[s, v] for v in range(2)], 0) - other] for s in ("R1", "R2")},
           "gap_view": {VIEWS[v]: [ends(x) for x in np.mean([got[s, v] for s in ("R1", "R2")], 0) - got["A", v]] for v in range(2)}}
    both, left = np.concatenate(list(codes["A"]), 1), {}  # question 4: the same thing out of every code
    for k in ("R", "R1", "R2"):
        for v in range(2):
            z = C.standardize_on(codes[k][v], np.arange(n_train))
            left[k, v] = z[new] - D.ridge(both[:n_train], both[n_train:], z[:n_train])
    same, cross = np.zeros((REGIONS, draws + 1)), np.zeros((REGIONS, draws + 1))
    pairs = list(permutations(("R", "R1", "R2"), 2))
    for g in range(REGIONS):
        for i, j in pairs:
            for v in range(2):
                for w, into in ((v, same), (1 - v, cross)):
                    into[g] += score(*D.cross_fit(block(left[i, v], g), block(left[j, w], g))) / (2 * len(pairs))
    out.update(same=[ends(x) for x in [*same, same.mean(0)]], cross=[ends(x) for x in [*cross, cross.mean(0)]])
    return out


# --- the statistics ------------------------------------------------------------------------------------------------------


def named(gains, sds, level=LEVEL):
    """Benjamini-Hochberg over all of them (two-sided normal p from gain / SD), gains above 0 only."""
    gains = np.asarray(gains, float)
    p = np.array([math.erfc(abs(g) / (s + 1e-12) / math.sqrt(2)) for g, s in zip(gains, sds)])
    order = np.argsort(p)
    ok = np.flatnonzero(p[order] <= level * np.arange(1, len(p) + 1) / len(p))
    keep = np.zeros(len(p), bool)
    keep[order[: ok[-1] + 1 if len(ok) else 0]] = True
    return keep & (gains > 0)


def key_of(f):
    return f["table"], f["name"]


def join(parts):
    """Group results from the parts: means and differences with intervals; the resamples stay on the cluster."""
    j = {c: json.loads(Path(parts, f"{c}.json").read_text()) for c in CODES}
    b = {c: np.load(Path(parts, f"{c}.npy")) for c in CODES}
    feats = [key_of(f) for f in j["R"]["features"]]
    assert all([key_of(f) for f in j[c]["features"]] == feats for c in WHOLE) and len(set(feats)) == len(feats) == 661, "another list of features"
    r = {c: np.array([f["r"] for f in j[c]["features"]]) for c in CODES}
    out = {"features": [], "miss": max(x["miss"] for x in j.values()), "split_r2": {c: j[c]["split_r2"] for c in ("S", "MS")}, "structure": json.loads(Path(parts, "structure.json").read_text())}
    gain, mirror = b["R"] - b["S"], b["A"] - b["MS"]
    for i, f in enumerate(j["R"]["features"]):
        out["features"].append({**{k: f[k] for k in ("table", "name", "family", "n", "held")}, **{c: float(r[c][i]) for c in WHOLE}, "views": {c: j[c]["features"][i]["views"] for c in WHOLE},
                                "gain_ci": ends(np.r_[0, gain[:, i]])[1:], "gain_sd": float(gain[:, i].std()), "mirror_sd": float(mirror[:, i].std())})
    sets = {"FreeSurfer, all 506": [i for i, k in enumerate(feats) if k[0] != "clinical"], SETS[0]: [i for i, k in enumerate(feats) if k[0] == "whole"],
            SETS[1]: [i for i, k in enumerate(feats) if k[0] == "own"], "clinical, 155": [i for i, k in enumerate(feats) if k[0] == "clinical"]}
    assert len(sets["clinical, 155"]) == 155
    out["M"] = {}
    for name, ix in sets.items():
        m = {c: np.r_[r[c][ix].mean(), b[c][:, ix].mean(1)] for c in WHOLE}
        out["M"][name] = {**{c: ends(x) for c, x in m.items()}, "L": ends(m["R"] - m["A"]), "d": ends(m["S"] - (m["R"] + m["A"]) / 2), "R-S": ends(m["R"] - m["S"]), "A-MS": ends(m["A"] - m["MS"])}
    at, out["put_back"], out["put_back_each"] = {k: i for i, k in enumerate(feats)}, [], {}
    wanted = [(SETS[0], [k for k in feats if k[0] == "whole"]), (SETS[1], [k for k in feats if k[0] == "own"]), *((t, [("clinical", t)]) for t in FIXED)]
    for g, c in enumerate(PUT):
        mine = {key_of(f): i for i, f in enumerate(j[c]["features"])}
        for name, ks in wanted:
            new, old = [mine[k] for k in ks], [at[k] for k in ks]
            d = b[c][:, new].mean(1) - b["S"][:, old].mean(1)
            out["put_back"].append({"region": g, "target": name, "gain": float(r[c][new].mean() - r["S"][old].mean()), "ci": ends(np.r_[0, d])[1:], "sd": float(d.std())})
        out["put_back_each"][c] = {k[1]: float(r[c][mine[k]] - r["S"][at[k]]) for k in wanted[0][1]}  # each FreeSurfer measure alone, described
    return out


def lead_word(m):
    if not m["L"][1] > 0:
        return "no lead to split"
    return "needs the extra part" if m["d"][2] < 0 else "does not need the extra part" if m["d"][1] > 0 else "split"


def scan_word(s, x):
    if s[0] < 0.05:
        return "nothing to test"
    if x[0] >= 0.05 and x[1] > 0 and x[0] >= s[0] / 2:
        return "both scans show it"
    return "tied to one scan type" if x[0] < s[0] / 4 else "partly"


def holds(st):
    return [g for g in range(REGIONS) if st["gap"][g][0] >= GAP and st["gap"][g][1] > 0 and all(st["gap_run"][s][g][0] >= GAP for s in ("R1", "R2"))]


def verdicts(sc):
    cl, pb, st = [f for f in sc["features"] if f["table"] == "clinical"], sc["put_back"], sc["structure"]
    up = named([f["R"] - f["S"] for f in cl], [f["gain_sd"] for f in cl])
    mi = named([f["A"] - f["MS"] for f in cl], [f["mirror_sd"] for f in cl])
    put = named([x["gain"] for x in pb], [x["sd"] for x in pb])
    return {"lead": lead_word(sc["M"]["FreeSurfer, all 506"]), "gains": [f["name"] for f, k in zip(cl, up) if k], "mirror": [f["name"] for f, k in zip(cl, mi) if k],
            "alone": [f["name"] for f in cl if f["U"] >= ALONE], "holds": holds(st), "placed": [(x["target"], x["region"], x["gain"]) for x, k in zip(pb, put) if k],
            "scan": scan_word(st["same"][-1], st["cross"][-1])}


def write_csv(path, head, rows):
    with open(path, "w", newline="") as h:
        w = csv.writer(h)
        w.writerow(head)
        w.writerows(rows)


def rules(a):
    text = Path(a.score).read_text()
    sc, ref = json.loads(text), json.loads(Path(a.ref330).read_text())
    where = json.loads(Path(a.homes).read_text())["place"]
    place = [f"g{g:02d} ({w})" for g, w in enumerate(where)]
    old = {(t, n): v for t in ("whole", "own") for n, v in zip(ref["names"], ref["tables"][t]["per_measure"]["F16"])}
    far = max(abs(f["R"] - old[key_of(f)]) for f in sc["features"] if f["table"] != "clinical")
    gates = {f"stage 330's reads repeat (largest distance {far:.1e})": far <= 1e-6, f"S + U = R ({sc['miss']:.1e})": sc["miss"] <= 1e-10, "made-up check": sc["madeup"] is True, "no subject ID": SUBJECT_ID.search(text) is None}
    lines = ["GATES"] + [f"  {k}: {'passes' if v else 'FAILS'}" for k, v in gates.items()]
    if not all(gates.values()):
        lines.append("A GATE FAILS: NOTHING IS READ")
        Path(a.out, "rules.txt").write_text("\n".join(lines) + "\n")
        return print("\n".join(lines))
    v, st, cl = verdicts(sc), sc["structure"], [f for f in sc["features"] if f["table"] == "clinical"]

    def f3(x):
        return f"{x[0]:+.3f} [{x[1]:+.3f}, {x[2]:+.3f}]"

    def one(f):
        return f"     {f['name']}: R {f['R']:.3f} A {f['A']:.3f} S {f['S']:.3f} U {f['U']:.3f}, gain {f['R'] - f['S']:+.3f} [{f['gain_ci'][0]:+.3f}, {f['gain_ci'][1]:+.3f}]{' GAINS' if f['name'] in v['gains'] else ''}"

    p = sc["split_r2"]
    lines += [f"\nHow much of one code the other predicts (new people, T1 / FLAIR): R from A {p['S'][0]:.3f} / {p['S'][1]:.3f}; A from R {p['MS'][0]:.3f} / {p['MS'][1]:.3f}",
              f"\n1. DOES THE LEAD NEED THE EXTRA PART? {v['lead'].upper()}"]
    lines += [f"  {name}: " + "; ".join(f"{k} {f3(m[k])}" for k in (*WHOLE, "L", "d", "R-S", "A-MS")) for name, m in sc["M"].items()]
    lines.append(f"\n2. WHICH BIOMARKERS NEED IT? {len(v['gains'])} of 155 gain (mirror, the autoencoder's extra: {len(v['mirror'])}); U alone at {ALONE} or more: {', '.join(v['alone']) or 'none'}")
    was = [f for f in json.loads(Path(a.ref294).read_text())["clinical"]["features"] if f["in_rules"]]
    was_up = named([f["R"]["r"] - f["S"]["r"] for f in was], [(f["R_minus_S_ci"][1] - f["R_minus_S_ci"][0]) / 3.92 for f in was])
    was_up = {f["name"] for f, k in zip(was, was_up) if k}
    for fam in sorted({f["family"] for f in cl}):
        fs = [f for f in cl if f["family"] == fam]
        lines.append(f"  {fam}: {sum(f['name'] in v['gains'] for f in fs)} of {len(fs)} gain (whole brain, stage 294: {sum(f['name'] in was_up for f in fs)}); mirror {sum(f['name'] in v['mirror'] for f in fs)}; mean "
                     + ", ".join(f"{c} {np.mean([f[c] for f in fs]):.3f}" for c in "RASU"))
        lines += [one(f) for f in fs if fam != "white matter" or f["name"] in ("wmh_ucd", "md", "fa", "ad", "rd")]
    lines.append(f"\n3. WHERE? Without labels: {len(v['holds'])} of 16 regions hold an extra part: {', '.join(place[g] for g in v['holds']) or 'none'}")
    for g in np.argsort([-x[0] for x in st["gap"][:REGIONS]]):
        lines.append(f"  {place[g]}: gap {f3(st['gap'][g])} (other runs {st['own'][g][0]:.3f}, autoencoder {st['other'][g][0]:.3f}); run 1 alone {st['gap_run']['R1'][g][0]:+.3f}, run 2 alone {st['gap_run']['R2'][g][0]:+.3f}; T1 {st['gap_view']['T1'][g][0]:+.3f}, FLAIR {st['gap_view']['FLAIR'][g][0]:+.3f}; "
                     f"same scan {st['same'][g][0]:.3f}, other scan {st['cross'][g][0]:.3f}")
    lines.append(f"  whole code: gap {f3(st['gap'][-1])} (other runs {st['own'][-1][0]:.3f}, autoencoder {st['other'][-1][0]:.3f})")
    lines.append("  With labels (one region's extra put back), named at 5% over 240: " + ("; ".join(f"{t} in {place[g]} {q:+.3f}" for t, g, q in sorted(v["placed"], key=lambda x: -x[2])) or "none"))
    for t in (*SETS, *FIXED):
        top = sorted((x for x in sc["put_back"] if x["target"] == t), key=lambda x: -x["gain"])[:3]
        lines.append(f"     {t}: largest " + "; ".join(f"{place[x['region']]} {x['gain']:+.3f} [{x['ci'][0]:+.3f}, {x['ci'][1]:+.3f}]" for x in top))
    lines.append(f"\n4. DO BOTH SCANS SHOW IT? {v['scan'].upper()}: same scan type {f3(st['same'][-1])}, other {f3(st['cross'][-1])}")
    write_csv(Path(a.out, "biomarkers.csv"), "table measure family people new_people contrastive autoencoder shared_part extra_alone gain gain_low gain_high gains".split(),
              [[f["table"], f["name"], f["family"], f["n"], f["held"], *(f"{f[c]:.4f}" for c in "RASU"), f"{f['R'] - f['S']:.4f}", *(f"{q:.4f}" for q in f["gain_ci"]),
                ("yes" if f["name"] in v["gains"] else "no") if f["table"] == "clinical" else ""] for f in sc["features"]])
    back = {(x["region"], x["target"]): x["gain"] for x in sc["put_back"]}
    write_csv(Path(a.out, "regions.csv"), ["region", "place", "gap", "gap_low", "gap_high", "same_scan", "other_scan", *("put back: " + t for t in (*SETS, *FIXED))],
              [[f"g{g:02d}", where[g], *(f"{q:.4f}" for q in st["gap"][g]), f"{st['same'][g][0]:.4f}", f"{st['cross'][g][0]:.4f}", *(f"{back[g, t]:.4f}" for t in (*SETS, *FIXED))] for g in range(REGIONS)])
    Path(a.out, "rules.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


# --- made-up codes -------------------------------------------------------------------------------------------------------


def world(seed, planted, n=700, units=12):
    """Every region holds 3 factors of its own in all codes; each run adds noise. The contrastive runs' planted regions also hold the hidden factor e."""
    r = np.random.default_rng([377, seed])
    f, e, codes = r.standard_normal((n, REGIONS, 3)), r.standard_normal(n), {}
    for k in FILES:
        views = []
        for _ in VIEWS:
            cols = []
            for g in range(REGIONS):
                h = np.column_stack([f[:, g], e if g in planted and k != "A" else np.zeros(n)])
                cols.append(h @ r.standard_normal((4, units)) + 0.35 * r.standard_normal((n, units)))
            views.append(np.concatenate(cols, 1))
        codes[k] = np.stack(views)
    return codes, np.column_stack([e + 0.7 * r.standard_normal(n), f[:, 5, 0] + 0.7 * r.standard_normal(n), r.standard_normal(n)])


def madeup(worlds):
    good = True
    for seed in worlds:
        planted, n_train = WORLDS[seed], 500
        codes, y = world(seed, planted)
        st, rows, got = structure(codes, n_train, draws=200), np.arange(700), {}
        for c in ("R", "S", *PUT):
            x, miss, _ = build(codes, c, n_train)
            assert miss < 1e-10
            got[c] = read_one(x, n_train, rows, y, None, 281)
        up = named(got["R"][0] - got["S"][0], (got["R"][1] - got["S"][1]).std(0))
        put = named(np.concatenate([got[c][0] - got["S"][0] for c in PUT]), np.concatenate([(got[c][1] - got["S"][1]).std(0) for c in PUT])).reshape(REGIONS, 3)
        where = [(int(g), int(t)) for g, t in np.argwhere(put)]
        ok = holds(st) == list(planted) and list(up) == [bool(planted), False, False] and bool(where) == bool(planted) and all(t == 0 and g in planted for g, t in where)
        if planted:
            ok = ok and scan_word(st["same"][3], st["cross"][3]) == "both scans show it"
        good = good and bool(ok)
        print(f"made-up {seed}, planted {planted}: regions {holds(st)}, labels that gain {[bool(q) for q in up]} ({got['R'][0].round(2)} against {got['S'][0].round(2)}), placed {where}, "
              f"region 3 same {st['same'][3][0]:.2f} other {st['cross'][3][0]:.2f}: {'ok' if ok else 'WRONG'}", flush=True)
    print("MADEUP PASSES" if good else "MADEUP FAILS", flush=True)
    return good


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("madeup").add_argument("worlds", nargs="*", type=int)
    sub.add_parser("list")
    r = sub.add_parser("read")
    r.add_argument("out")
    r.add_argument("code", choices=CODES)
    for flag in ("--adni", "--anchors", "--freesurfer", "--manifest", "--demographics", "--apoe", "--plasma", "--mmse", "--tables146", "--tables173", "--ashs"):
        r.add_argument(flag, required=True)
    s = sub.add_parser("structure")
    s.add_argument("out")
    s.add_argument("--adni", required=True)
    j = sub.add_parser("join")
    j.add_argument("out")
    j.add_argument("--parts", required=True)
    u = sub.add_parser("rules")
    u.add_argument("score")
    for flag in ("--ref330", "--ref294", "--homes", "--out"):
        u.add_argument(flag, required=True)
    a = p.parse_args()
    if a.cmd == "madeup":
        raise SystemExit(0 if madeup(a.worlds or list(WORLDS)) else 1)
    if a.cmd == "list":
        print("\n".join(CODES))
    elif a.cmd == "read":
        read_cmd(a)
    elif a.cmd == "structure":
        codes, ids = load(a.adni)
        Path(a.out).write_text(json.dumps(structure(codes, len(ids[0]))))
        print("STRUCTURE", flush=True)
    elif a.cmd == "join":
        Path(a.out).write_text(json.dumps({**join(a.parts), "madeup": True}))
        print("JOINED", flush=True)
    else:
        rules(a)


if __name__ == "__main__":
    main()
