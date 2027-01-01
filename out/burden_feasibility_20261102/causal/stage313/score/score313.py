"""Stage 313's scorer (rules in causal/stage313/NOTES.md, written 22 Dec 2026 12:21, before this code or any result): at 1 mm,
what does the contrastive loss alone keep (R1 against P1), and does a narrower code lose it (R256, R128, R64)? Saved codes
only; nothing is trained. The split is split313.target; the maps, the memorising, stage 309's gap and the reads of
FreeSurfer's table are earlier stages' functions, unchanged.

  python score313.py curves OUT.json --adni DIR                     # held-out losses, stopping points, gate T
  python score313.py split OUT.json --adni DIR --bank DIR --maps MAPS.npz --anchors CSV --freesurfer CSV --manifest CSV
  python score313.py gap OUT.json --adni DIR
  python score313.py memory OUT.json --adni DIR
  python score313.py read OUT.npz --kind K --how T1|FLAIR|both|average --adni DIR --anchors CSV --freesurfer CSV --manifest CSV ...
  python score313.py join OUT.json --parts DIR --adni DIR           # all of the above on the cluster
  python score313.py rules SCORE.json --sim SIM_summary.json [--dir DIR]                                          # PC

Only group results are written: no subject ID, no per-person value.
"""
import argparse
import json
import re
import time
from multiprocessing import get_context
from pathlib import Path

import numpy as np

import split311 as X
import split313 as Y

RUN = "adni_n4_192_codebatch_predict0_{}_scanonly_s{}"
TWIN = {42: 16000, 1: 10000, 2: 12000}  # R1's stopping points (stage 290)
WIDTHS = {"R256": 256, "R128": 128, "R64": 64}
UNITS = {"R1": 512, "P1": 512, "P1t": 512, **WIDTHS, "Rstop": 512, "ae512": 512, "C1": 64, "A1": 64, "C2": 64, "A2": 64}
PEOPLE = (1121, 431)
ARMS = {  # arm -> (code, the other loss's 1 mm code, rule 1's control, narrower codes for rule 4)
    "R1": ("R1", "P1", True, tuple(WIDTHS)), "P1": ("P1", "R1", True, ()),
    "R1t": ("R1", "P1t", True, ()), "P1t": ("P1t", "R1", True, ()),  # P1 read at R1's step
    **{w: (w, "P1", False, ()) for w in WIDTHS},
    "R64_A1": ("R64", "A1", False, ()), "A1_R64": ("A1", "R64", False, ()),  # stage 180's 64-unit autoencoder
    "C1_A1": ("C1", "A1", False, ()), "A1_C1": ("A1", "C1", False, ()), "R1_A1": ("R1", "A1", False, ())}  # stage 311's pairs, with the fair cut
COARSE = {"C1_A1": ("C2", "A2"), "A1_C1": ("C2", "A2")}  # stage 311's 2 mm codes for these two; split313's for every other arm
STAGE_311 = {"C1_A1": .040, "A1_C1": .003, "R1_A1": .031}  # what stage 311 read with its own cut (same scan type only)
MAPPED = ("R1", "P1")
COPIES = {arm: (1, .5, .25, .125) for arm in ("R1", "P1", "C1_A1", "R1_A1")}  # gate P: how strong a copy of the own part is put into the other code
C1_ONLY = 0.03977024362410428  # stage 311's contrastive code, repeated here as a check of the reader
LESIONS_304 = {"one": .5437, "both": .6450}  # stage 304: R_stop's lesion load
TOL = .002
HELDOUT_MAX = .364  # gate T for P1
LESION = "ST128SV"
READ_KINDS = ("R1", "P1", "P1t", *WIDTHS, "A1", "Rstop")
HOW = ("T1", "FLAIR", "both", "average")  # both: T1 and FLAIR codes side by side; average: stage 314's averaged code
ID_PATTERN = re.compile(r"[0-9]{3}_S_[0-9]{3,5}")


def stops(adni, tag):
    return [int(x) for x in (Path(adni) / f"stage313/stops/{tag}.txt").read_text().split()]


def paths(adni):
    """kind -> seed -> (file, the step it must record, or None)."""
    import score311 as S

    a, out = Path(adni), {}
    export = lambda name, s, step: (a / f"stage313/exports/{RUN.format(name, s)}_step{step}.npz", step)
    for kind in ("Rstop", "ae512", "C1", "A1", "C2", "A2"):
        out[kind] = {s: (S.path_of(a, kind, s), 1000 * S.STOPPED[kind][1][s] if kind in S.STOPPED else None) for s in X.SEEDS}
    out["R1"] = {s: (S.path_of(a, "B1", s), TWIN[s]) for s in X.SEEDS}
    out["P1"] = {s: export("c512_20k_j3_aerecon5", s, stops(a, f"P1_s{s}")[0]) for s in X.SEEDS}
    out["P1t"] = {s: export("c512_20k_j3_aerecon5", s, TWIN[s]) for s in X.SEEDS}
    for w, u in WIDTHS.items():
        out[w] = {s: export(f"c{u}_20k_j3_aeenc5", s, stops(a, f"{w}_s{s}")[0]) for s in X.SEEDS}
    return out


def load(adni, kinds):
    """kind -> seed -> (training (2, n, units), new (2, m, units)) as saved, and the people (gate I)."""
    files, codes, ids = paths(adni), {}, None
    for kind in kinds:
        codes[kind] = {}
        for s in X.SEEDS:
            f, step = files[kind][s]
            with np.load(f, allow_pickle=True) as d:
                these = (d["ids_train"].astype(str), np.concatenate([d["ids_val"], d["ids_test"]]).astype(str))
                tr = np.asarray(d["code_train"], dtype=np.float64)
                new = np.concatenate([d["code_val"], d["code_test"]], axis=1).astype(np.float64)
                if step is not None and int(json.loads(str(d["meta"]))["step"]) != step:
                    raise SystemExit(f"gate I fails: {kind} seed {s} is not at step {step}")
            ids = ids or these
            if not (np.array_equal(ids[0], these[0]) and np.array_equal(ids[1], these[1])):
                raise SystemExit(f"gate I fails: {kind} seed {s} holds other people, or another order")
            if tr.shape != (2, len(ids[0]), UNITS[kind]) or new.shape != (2, len(ids[1]), UNITS[kind]) or (len(ids[0]), len(ids[1])) != PEOPLE:
                raise SystemExit(f"gate I fails: {kind} seed {s} has shapes {tr.shape} and {new.shape}")
            if not (np.isfinite(tr).all() and np.isfinite(new).all()):
                raise SystemExit(f"gate I fails: {kind} seed {s} holds a value that is not finite")
            codes[kind][s] = (tr, new)
    return codes, ids


def standard(codes):
    out = {}
    for kind, seeds in codes.items():
        out[kind] = {}
        for s, (tr, new) in seeds.items():
            pairs = [X.standardized(tr[v], new[v]) for v in range(2)]
            out[kind][s] = tuple(np.stack([p[i] for p in pairs]) for i in (0, 1))
    return out


# --- the split, the maps and the grain -------------------------------------------------------------------------------

_W = {}


def start_worker(adni):
    codes, ids = load(adni, UNITS)
    _W.update(codes=standard(codes), labels=X.fold_labels(len(ids[0])), counts=X.resample_counts(len(ids[1])))


def one_target(job):
    arm, s, v = job
    if arm == "C1":  # stage 311's main contrastive code, with stage 311's own split (the check, and the grain)
        n, part, hyper = X.study(_W["codes"], "C1", "A1", ("C2", "A2"), s, v, _W["labels"], _W["counts"], control=False, cross_scan=False)
        return arm, s, v, n, part, hyper
    kind, other, control, narrow = ARMS[arm]
    n, part, hyper = Y.target(_W["codes"], kind, other, s, v, _W["labels"], _W["counts"], coarse=COARSE.get(arm, Y.COARSE), narrow=narrow, control=control,
                              copies=COPIES.get(arm, ()))
    return arm, s, v, n, part if arm in MAPPED else None, hyper


def aggregate(results):
    """Every number: the median over seeds of the mean over scans, with its interval; the rules' differences and ratios on
    the same resamples of people."""
    per, out, boots = {}, {}, {}
    for arm, s, v, numbers, _, hyper in results:
        for name, value in numbers.items():
            per.setdefault((arm, name), {})[(s, v)] = value
        out.setdefault(arm, {}).setdefault("hyper", {})[f"{s}_{X.VIEWS[v]}"] = [list(h) for h in hyper]
    for (arm, name), vals in per.items():
        point, boot, seeds = X.over_seeds(vals)
        boots[arm, name] = (point, boot)
        views = {X.VIEWS[v]: float(np.median([vals[(s, v)][0] for s in X.SEEDS])) for v in range(2)}
        out[arm][name] = {"point": point, "interval": X.interval(boot), "seeds": seeds, "views": views}
    rules = {}
    for tag, c, r in (("own", "R1", "P1"), ("twin", "R1t", "P1t"), ("units_64", "R64_A1", "A1_R64")):
        (pc, bc), (pr, br) = boots[c, "only"], boots[r, "only"]
        rules[f"D_{tag}"] = {"point": pc - pr, "interval": X.interval(bc - br)}
    for arm in ARMS:
        p, iv = Y.ratio(boots[arm, "from_other_scan"], boots[arm, "only"])
        rules[f"o_{arm}"] = {"point": p, "interval": iv}
    for arm, strengths in COPIES.items():
        for r in strengths:
            p, iv = Y.ratio(boots[arm, f"only_copy_{r}"], boots[arm, "only"])
            rules[f"left_{arm}_{r}"] = {"point": p, "interval": iv}
    for w in WIDTHS:
        p, iv = Y.ratio(boots["R1", f"by_{w}"], boots["R1", "only"])
        rules[f"kappa_{w}"] = {"point": p, "interval": iv}
    return out, rules


def split_cmd(a):
    import score311 as S

    t0 = time.time()
    log = lambda m: print(f"[{time.time() - t0:6.0f} s] {m}", flush=True)
    raw, ids = load(a.adni, UNITS)
    codes, n_train = standard(raw), len(ids[0])
    log(f"gate I: {len(codes)} kinds of code, three seeds each, {n_train} and {len(ids[1])} people in one order, at the steps named")
    jobs = sorted(((arm, s, v) for arm in (*ARMS, "C1") for s in X.SEEDS for v in range(2)), key=lambda j: not (j[0] in ARMS and ARMS[j[0]][2]))
    results = []
    with get_context("spawn").Pool(a.processes, initializer=start_worker, initargs=(str(a.adni),)) as pool:
        for r in pool.imap_unordered(one_target, jobs, chunksize=1):
            results.append(r)
            log(f"split {r[0]} seed {r[1]} {X.VIEWS[r[2]]}")
    out = {"people": [len(ids[0]), len(ids[1])]}
    out["split"], out["rules"] = aggregate([r for r in results if r[0] != "C1"])
    again = X.over_seeds({(s, v): n["only"] for arm, s, v, n, _, _ in results if arm == "C1"})[0]
    out["check_311"] = {"C1_only": again, "difference": again - C1_ONLY, "passes": abs(again - C1_ONLY) <= TOL}
    save(a.out, out)
    log(f"split done; stage 311's .040 repeated as {again:.4f}")
    parts = {}
    for arm, s, v, _, part, _ in results:
        if part is not None:
            parts.setdefault((arm, v), {})[s] = part
    # stage 311's white-matter grain: the first direction of the main contrastive code's own part, read from every code here
    grain = {v: X.directions(parts["C1", v])[0][:, 0] for v in range(2)}
    fit, held = np.arange(n_train), np.arange(n_train, sum(out["people"]))
    out["grain"] = {}
    for kind in codes:
        per = {s: [S.read_share(np.vstack([codes[kind][s][i][v] for i in (0, 1)]), grain[v], fit, held) for v in range(2)] for s in X.SEEDS}
        out["grain"][kind] = {"point": float(np.median([np.mean(p) for p in per.values()])), "seeds": {str(s): [float(x) for x in p] for s, p in per.items()}}
    save(a.out, out)
    log("grain read")
    # the maps of R1's and P1's own parts, as stage 311 drew them
    S.MAPPED = MAPPED
    dirs = {arm: {v: X.directions(parts[arm, v]) for v in range(2)} for arm in MAPPED}
    out["directions"], scores = {}, {}
    for v in range(2):
        columns, values = [], []
        for arm in MAPPED:
            s, share, agree, _ = dirs[arm][v]
            for d in range(X.N_DIR):
                columns.append(S.column(arm, v, d))
                values.append(s[:, d])
                out["directions"][columns[-1]] = {"share_of_part": float(share[d]), "seeds_agree": [float(x) for x in agree[:, d]],
                                                  "r_with_grain": float(np.corrcoef(s[held, d], grain[v][held])[0, 1])}
        for arm in MAPPED:
            for s, piece in zip(X.SEEDS, dirs[arm][v][3]):
                for d in range(X.N_DIR):
                    columns.append(f"{S.column(arm, v, d)}_seed{s}")
                    values.append(piece[:, d])
        scores[v] = (columns, np.column_stack(values))
    save(a.out, out)
    passed, sharp = S.scan_pass(a.bank, scores, ids, a.threads, log)
    arrays, out["maps"] = S.describe_maps(passed, a.crop)
    np.savez_compressed(a.maps, **arrays)
    del passed, arrays
    save(a.out, out)
    log("maps written")
    out["predicted_by"] = S.predicted_by(parts, codes, S.families(a, ids, sharp), n_train)
    save(a.out, out)
    log("SPLIT DONE")


# --- the described reads ---------------------------------------------------------------------------------------------


def gap_cmd(a):
    """Stage 309's gap for R1 against P1, at P1's own stop and at R1's step."""
    import score309 as Q

    codes, ids = load(a.adni, ("R1", "P1", "P1t"))
    flat = {f"{k}_s{s}": np.concatenate(c, axis=1) for k, seeds in codes.items() for s, c in seeds.items()}
    Q.ARMS.update({k: [f"{k}_s{s}" for s in X.SEEDS] for k in codes})
    out = {}
    for other in ("P1", "P1t"):
        Q.PAIRS[other] = ("R1", other)
        out[other] = Q.gap({k: x for k, x in flat.items() if k.split("_s")[0] in ("R1", other)}, len(ids[0]), other)
    save(a.out, out)
    print("GAP DONE", flush=True)


def memory_cmd(a):
    """Stage 188's memorising on each code's top 20 components, as stage 290 read R1."""
    import score290 as Z

    kinds = ("R1", "P1", "P1t", *WIDTHS)
    codes, ids = load(a.adni, kinds)
    got = Z.memorised({f"{k}_s{s}": c for k in kinds for s, c in codes[k].items()}, kinds, len(ids[0]))
    out = {k: {str(s): {"drop": r["own"]["drop"], "share": r["memorised_share"], "cross_seed": [float(x) for x in r["cross_seed"]]}
               for s, r in rows.items()} for k, rows in got.items()}
    known = json.loads((Path(a.adni) / "stage290/score.json").read_text())["groups"]["1mm"]["memorisation"]["R1stop"]
    out["check_290"] = max(abs(out["R1"][s]["drop"] - known[s]["own"]["drop"]) for s in out["R1"])
    save(a.out, out)
    print("MEMORY DONE", out["check_290"], flush=True)


def averaged(rep):
    """Stage 314's averaged code: each unit standardized in each scan type on the training people, then the two scan types
    averaged. Put in both places, so that the reader takes it as if it were the T1 code."""
    kind, units, parent, tr, new = rep
    z = [X.standardized(np.asarray(tr[v], dtype=np.float64), np.asarray(new[v], dtype=np.float64)) for v in range(2)]
    return (kind, units, parent, *(np.stack([(z[0][i] + z[1][i]) / 2] * 2) for i in (0, 1)))


def read_cmd(a):
    """Stage 304's reader on FreeSurfer's table (lesion load is one of its measures), from one scan type or both."""
    import adni_anchors as A
    import both304 as B

    files = {f"{a.kind}_s{s}": str(p) for s, (p, _) in paths(a.adni)[a.kind].items()}
    reps, ids = A.representations(files, {}, [], None)
    assert (len(ids[0]), len(ids[1])) == PEOPLE
    names, rows, y, cov, seed = B.table("whole", ids, a)
    if a.how == "average":
        reps = {k: averaged(r) for k, r in reps.items()}
    r2, boot, held = B.read(reps, rows, len(ids[0]), y, cov, seed, "T1" if a.how == "average" else a.how, list(files))
    np.savez(a.out, kind=a.kind, how=a.how, names=np.array(names, dtype=str), r2=r2, boot=boot, held=held, n=len(rows))
    print(f"READ {a.kind} {a.how}: {len(names)} measures, {len(rows)} people, {held} held out", flush=True)


def logged(text, name, step):
    """The training loss ``name`` averaged over the 50 steps to ``step``, from the training log (the last such line)."""
    found = re.findall(rf"^step +{step} .*?\b{name} ([0-9.]+)", text, flags=re.M)
    return float(found[-1]) if found else None


def curves_cmd(a):
    """Held-out loss curves, stopping points and gate T, from each run's report and log."""
    import stop313

    out = {}
    runs = {f"P1_s{s}": ("c512_20k_j3_aerecon5", s, "rebuild", "recon") for s in X.SEEDS}
    runs.update({f"R1_s{s}": ("c512_20k_j3_aeenc5", s, "contrastive", "global") for s in X.SEEDS})
    runs.update({f"{w}_s{s}": (f"c{u}_20k_j3_aeenc5", s, "contrastive", "global") for w, u in WIDTHS.items() for s in X.SEEDS})
    for tag, (name, s, kind, loss) in runs.items():
        run = RUN.format(name, s)
        curve = stop313.curve(Path(a.adni) / f"runs/{run}/report.json", kind)
        text = (Path(a.adni) / f"logs/{run}.log").read_text(errors="replace")
        first, last = logged(text, loss, 50), logged(text, loss, 20000)
        rec = {"curve": {str(k): v for k, v in curve.items()}, "stop": stop313.stop(curve), "train_first": first, "train_last": last,
               "restarts": len(re.findall("^resumed after step", text, flags=re.M))}
        rec["trained"] = first is not None and last is not None and last <= first / 2
        if kind == "rebuild":
            rec["trained"] = rec["trained"] and curve[rec["stop"]] <= HELDOUT_MAX
        named = {**{f"R1_s{q}": TWIN[q] for q in X.SEEDS}}.get(tag) or stops(a.adni, tag)[0]
        rec["stop_as_exported"] = named == rec["stop"]
        out[tag] = rec
    save(a.out, out)
    print("CURVES DONE", {k: (v["stop"], v["trained"]) for k, v in out.items()}, flush=True)


def save(path, out):
    tmp = Path(str(path) + ".part")
    tmp.write_text(json.dumps(out, indent=1))
    tmp.replace(path)


def join_cmd(a):
    parts = Path(a.parts)
    out = {k: json.loads((parts / f"{k}.json").read_text()) for k in ("curves", "split", "gap", "memory")}
    ref = json.loads((Path(a.adni) / "stage281/score.json").read_text())["freesurfer"]["whole"]["features"]
    readable = {f["name"]: f["image_readable_old"] for f in ref}
    got, reads = {}, {}
    for kind in READ_KINDS:
        for how in HOW:
            with np.load(parts / f"read_{kind}_{how}.npz", allow_pickle=False) as d:
                names, r2, boot = [str(x) for x in d["names"]], d["r2"], d["boot"].astype(np.float64)
                keep, j = np.array([readable[x] for x in names]), names.index(LESION)
                got[kind, how] = {"lesion": (r2[:, j], boot[:, :, j]), "mean": (r2[:, keep].mean(1), boot[:, :, keep].mean(2))}
        got[kind, "one"] = {m: tuple((got[kind, "T1"][m][i] + got[kind, "FLAIR"][m][i]) / 2 for i in (0, 1)) for m in ("lesion", "mean")}
    med = {(k, h, m): (float(np.median(v[m][0])), np.median(v[m][1], 0)) for (k, h), v in got.items() for m in v}
    for (kind, how, m), (p, b) in med.items():
        reads.setdefault(kind, {}).setdefault(how, {})[m] = {"point": p, "interval": X.interval(b), "seeds": [float(x) for x in got[kind, how][m][0]]}
    out["reads"] = reads
    out["read_differences"] = {f"{x} - {y}": {h: {m: {"point": med[x, h, m][0] - med[y, h, m][0], "interval": X.interval(med[x, h, m][1] - med[y, h, m][1])}
                               for m in ("lesion", "mean")} for h in ("one", "both", "average")} for x, y in (("R1", "P1"), ("R1", "P1t"), ("R256", "R1"), ("R128", "R1"), ("R64", "R1"), ("R64", "A1"))}
    out["check_304"] = max(abs(reads["Rstop"][h]["lesion"]["point"] - v) for h, v in LESIONS_304.items())
    save(a.out, out)
    if ID_PATTERN.search(Path(a.out).read_text()):
        raise SystemExit("REFUSED: the result holds a subject ID")
    print("JOINED", flush=True)


# --- the rules (PC) --------------------------------------------------------------------------------------------------


def num(x, d=3, sign=False):
    return re.sub(r"(?<![0-9])0\.", ".", f"{x:+.{d}f}" if sign else f"{x:.{d}f}")


def show(r, d=3, sign=False):
    return f"{num(r['point'], d, sign)} [{num(r['interval'][0], d, sign)}, {num(r['interval'][1], d, sign)}]"


def rules(score, sim, out_dir=None):
    text = Path(score).read_text()
    sc, sm = json.loads(text), json.loads(Path(sim).read_text())
    f, line, sp, ru, cu = sm["f"], sm["L"], sc["split"]["split"], sc["split"]["rules"], sc["curves"]
    trained = {k: [s for s in X.SEEDS if cu[f"{k}_s{s}"]["trained"]] for k in ("P1", "R1", *WIDTHS)}
    gates = {"I (same people, right steps)": sc["split"]["people"] == list(PEOPLE) and all(c["stop_as_exported"] for c in cu.values()),
             "T (P1 trained)": len(trained["P1"]) == 3, "T (contrastive trained)": all(len(trained[k]) == 3 for k in ("R1", *WIDTHS)),
             "N (simulation)": sm["gate_N"], "S (no subject ID)": not ID_PATTERN.search(text),
             "check, stage 311's number": sc["split"]["check_311"]["passes"], "check, stage 290's memorising": sc["memory"]["check_290"] <= TOL,
             "check, stage 304's lesion load": sc["check_304"] <= TOL}
    lines = ["== Stage 313: one change at a time at 1 mm (rules in NOTES.md)", "", "Gates: " + "; ".join(f"{k} {'passes' if v else 'FAILS'}" for k, v in gates.items()),
             f"f = {num(f, 4)}, L = {num(line, 4)}. Read at steps: " + "; ".join(f"{k} " + "/".join(str(cu[f'{k}_s{s}']['stop']) for s in X.SEEDS) for k in ("R1", "P1", *WIDTHS))]
    res = {"gates": gates, "f": f, "L": line}
    must = [k for k in gates if not k.startswith("T (P1")]
    if not all(gates[k] for k in must):
        lines.append("A gate fails: nothing is read.")
        return finish(lines, res, out_dir or Path(score).parent)
    words = {}
    for tag, r, p in (("own", "R1", "P1"), ("twin", "R1t", "P1t")):
        for arm in (r, p):
            q = sp[arm]
            words[arm] = Y.rule_1(q["only"]["point"], q["only"]["interval"][0], q["excess"]["interval"][0], f, line)
    seen = {arm: Y.gate_p({r: ru[f"left_{arm}_{r}"]["point"] for r in COPIES[arm]}) for arm in COPIES}
    res["gate_P"] = {arm: {"passes": p, "faintest_copy_seen": r, "the other code": Y.bound(p, r)} for arm, (p, r) in seen.items()}
    both = lambda a, b: words[a] if words[a] == words[b] else f"depends on the step ({words[a]} at P1's own stop, {words[b]} at R1's step)"
    if gates["T (P1 trained)"]:
        res["rule_1"], res["rule_1_mirror"] = both("R1", "R1t"), both("P1", "P1t")
        for key, arm in (("rule_1", "R1"), ("rule_1_mirror", "P1")):
            if words[arm] in ("yes", "a trace") and not seen[arm][0]:
                res[key] = f"cannot tell (it read: {res[key]}; but the test would miss a copy in the other code)"
        missed = [arm for arm in ("R1", "P1") if words[arm] in ("yes", "a trace") and not seen[arm][0]]
        res["rule_2"] = f"not read (gate P fails for {' and '.join(missed)})" if missed else Y.rule_2(ru["D_own"]["point"], *ru["D_own"]["interval"])
        for title, arm, twin, word in (("RULE 1, does the contrastive loss alone keep fine detail that rebuilding drops?", "R1", "R1t", res["rule_1"]),
                                       ("  mirror, does rebuilding keep fine detail that the contrastive loss drops?", "P1", "P1t", res["rule_1_mirror"])):
            q = sp[arm]
            lines += ["", f"{title} {word.upper()}", f"    2 mm codes predict {show(q['coarse'])}; the other loss adds {show(q['other'])}; only this loss {show(q['only'])} "
                      f"(seeds {', '.join(num(x) for x in q['only']['seeds'])}; T1 {num(q['only']['views']['T1'])}, FLAIR {num(q['only']['views']['FLAIR'])}); changes from run to run {show(q['rest'])}",
                      f"    control: after one run of the other loss {show(q['after_other'])}, after one more of its own {show(q['after_own'])}, difference {show(q['excess'], sign=True)}",
                      f"    with P1 at R1's step: only {show(sp[twin]['only'])}, difference {show(sp[twin]['excess'], sign=True)}",
                      f"    gate P, a copy of it put into the other loss's code: " + ", ".join(f"at {r:g} of its strength {show(ru[f'left_{arm}_{r}'], 2)} of 'only' is left" for r in COPIES[arm])
                      + (f". The faintest copy seen: {seen[arm][1]:g}" if seen[arm][0] else ". GATE P FAILS: a copy as strong as the original is missed"),
                      f"    so the other code {Y.bound(*seen[arm])}"]
        lines += ["", f"RULE 2, which loss keeps more of its own? {res['rule_2'].upper()}. D {show(ru['D_own'], sign=True)}; with P1 at R1's step {show(ru['D_twin'], sign=True)} "
                      f"({Y.rule_2(ru['D_twin']['point'], *ru['D_twin']['interval'])})"]
        if words["R1"] in ("yes", "a trace") and seen["R1"][0]:
            res["rule_3"] = Y.rule_3(ru["o_R1"]["point"], *ru["o_R1"]["interval"])
            lines.append(f"RULE 3, do both scans show it? {res['rule_3'].upper()}. From the other scan {show(sp['R1']['from_other_scan'])}, o {show(ru['o_R1'], 2)}; with P1 at R1's step {show(ru['o_R1t'], 2)}")
            res["rule_4"] = {w: Y.rule_4(ru[f"kappa_{w}"]["point"], *ru[f"kappa_{w}"]["interval"]) for w in WIDTHS}
            lines.append("RULE 4, does a narrower contrastive code keep it? " + "; ".join(f"{WIDTHS[w]} units {res['rule_4'][w].upper()} (κ {show(ru[f'kappa_{w}'], 2)})" for w in WIDTHS))
        else:
            res["rule_3"], res["rule_4"] = "not read", "not read"
            lines.append(f"RULES 3 and 4 are not read. o {show(ru['o_R1'], 2)}; κ " + ", ".join(f"{WIDTHS[w]}: {show(ru[f'kappa_{w}'], 2)}" for w in WIDTHS))
    else:
        lines += ["", f"Gate T fails for P1 (trained seeds: {trained['P1'] or 'none'}): rules 1 to 3 are not read. With two trained seeds the split must be repeated without the third."]
    lines += ["", "DESCRIBED (no rule)", "Each code: predicted by the 2 mm codes | the other loss adds | only its own kind | from the other scan | run to run"]
    names = {"R1": "contrastive 512", "P1": "autoencoder 512", "R256": "contrastive 256", "R128": "contrastive 128", "R64": "contrastive 64",
             "R64_A1": "contrastive 64, against stage 180's autoencoder 64", "A1_R64": "stage 180's autoencoder 64, against contrastive 64"}
    for arm, title in names.items():
        q = sp[arm]
        lines.append(f"  {title}: {num(q['coarse']['point'])} | {num(q['other']['point'])} | {show(q['only'])} | {num(q['from_other_scan']['point'])} | {num(q['rest']['point'])}")
    lines.append("Stage 311's pairs again, now with the fair cut (only its own kind; stage 311 read it with the same-scan cut):")
    for arm, title in (("C1_A1", "main contrastive 64, against stage 180's autoencoder 64"), ("A1_C1", "stage 180's autoencoder 64, against the main contrastive 64"),
                       ("R1_A1", "second contrastive model 512, against stage 180's autoencoder 64")):
        q = sp[arm]
        lines.append(f"  {title}: {show(q['only'])} (stage 311: {num(STAGE_311[arm])}); from the other scan {show(q['from_other_scan'])}, o {show(ru[f'o_{arm}'], 2)}"
                     + (f"; gate P: the other code {Y.bound(*seen[arm])}" if arm in seen else ""))
    g = sc["gap"]
    for other, title in (("P1", "own stop"), ("P1t", "R1's step")):
        iv = lambda r: f"{num(r['G'], sign=True)} [{num(r['lo'], sign=True)}, {num(r['hi'], sign=True)}]"
        lines.append(f"Stage 309's gap, P1 at {title}: contrastive {iv(g[other]['R1_k20'])}, autoencoder {iv(g[other][other + '_k20'])}")
    lines.append("Held-out loss at the stop: contrastive " + "; ".join(f"{k} " + "/".join(num(cu[f'{k}_s{s}']['curve'][str(cu[f'{k}_s{s}']['stop'])], 4) for s in X.SEEDS) for k in ("R1", *WIDTHS))
                 + "; autoencoder " + "/".join(num(cu[f"P1_s{s}"]["curve"][str(cu[f"P1_s{s}"]["stop"])], 4) for s in X.SEEDS))
    m = sc["memory"]
    lines.append("Memorising (own part's drop, seeds 42/1/2): " + "; ".join(f"{k} " + "/".join(num(m[k][str(s)]["drop"]) for s in X.SEEDS) for k in ("R1", "P1", "P1t", *WIDTHS)))
    for k in READ_KINDS:
        q = sc["reads"][k]
        lines.append(f"Reads, {k}: lesion load one scan {show(q['one']['lesion'])}, side by side {show(q['both']['lesion'])}, averaged {show(q['average']['lesion'])}; "
                     f"192 measures {num(q['one']['mean']['point'])}, {num(q['both']['mean']['point'])}, {num(q['average']['mean']['point'])}")
    for k, q in sc["read_differences"].items():
        lines.append(f"  {k}: " + "; ".join(f"{title} " + ", ".join(f"{word} {show(q[h][m], sign=True)}" for h, word in (("one", "one scan"), ("both", "side by side"), ("average", "averaged")))
                                            for m, title in (("lesion", "lesion load"), ("mean", "192 measures"))))
    s = sc["split"]
    lines.append("Stage 311's white-matter grain, share predicted: " + ", ".join(f"{k} {num(v['point'])}" for k, v in s["grain"].items()))
    for n, d in s["directions"].items():
        lines.append(f"  {n}: {num(d['share_of_part'], 2)} of the part, seeds agree {', '.join(num(x, 2) for x in d['seeds_agree'])}, r with the grain {num(d['r_with_grain'], 2, True)}, "
                     f"strongest brightness r {num(s['maps'][n]['brightness']['strongest'], 2)}, detail r {num(s['maps'][n]['detail']['strongest'], 2)}")
    for fam, q in s["predicted_by"].items():
        lines.append(f"  {fam} predicts " + ", ".join(f"{k} {num(v['point'])}" for k, v in q.items() if k != "people"))
    return finish(lines, res, out_dir or Path(score).parent)


def finish(lines, res, out_dir):
    text = "\n".join(lines) + "\n"
    (Path(out_dir) / "rules.txt").write_text(text)
    (Path(out_dir) / "rules.json").write_text(json.dumps(res, indent=1))
    print(text, end="")
    return res


def main():
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=("curves", "split", "gap", "memory", "read", "join", "rules"))
    p.add_argument("out")
    for flag in ("--adni", "--bank", "--bank2", "--maps", "--anchors", "--freesurfer", "--manifest", "--demographics", "--apoe", "--plasma", "--mmse",
                 "--tables146", "--tables173", "--ashs", "--parts", "--sim", "--kind"):
        p.add_argument(flag)
    p.add_argument("--how", choices=HOW)
    p.add_argument("--processes", type=int, default=8)
    p.add_argument("--threads", type=int, default=12)
    p.add_argument("--crop", type=int, default=64)
    p.add_argument("--dir")
    a = p.parse_args()
    if a.cmd == "rules":
        return rules(a.out, a.sim, a.dir)
    {"curves": curves_cmd, "split": split_cmd, "gap": gap_cmd, "memory": memory_cmd, "read": read_cmd, "join": join_cmd}[a.cmd](a)


if __name__ == "__main__":
    main()
