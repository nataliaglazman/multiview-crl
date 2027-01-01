"""Stage 315's scorer (rules in causal/stage315/NOTES.md, written 22 Dec 2026 13:34, before this code or any result): two losses
(contrastive, rebuilding) by four widths (512, 256, 128, 64 units) at 1 mm, three seeds each. Within a width only the loss
differs. The loader, the split with the fair cut, gate P and the reader are stage 313's (score313, split313), unchanged; the
reads of the models that stage 313 trained are its files. Saved codes only; nothing is trained.

  python score315.py curves OUT.json --adni DIR                    # held-out losses, stopping points, gate T
  python score315.py split OUT.json --adni DIR                     # rule 1, gate P
  python score315.py memory OUT.json --adni DIR
  python score315.py read OUT.npz --kind K --how T1|FLAIR|both|average --adni DIR --anchors CSV --freesurfer CSV --manifest CSV ...
  python score315.py join OUT.json --parts DIR --adni DIR          # rules 2 and 3; all of the above on the cluster
  python score315.py rules SCORE.json --sim SIM_summary.json --first STAGE313_rules.json [--dir DIR]                    # PC

Only group results are written: no subject ID, no per-person value.
"""
import json
import re
import sys
import time
from multiprocessing import get_context
from pathlib import Path

import numpy as np

import score313 as Z
import split311 as X
import split313 as Y

NARROW = (256, 128, 64)
PAIR = {512: ("R1", "P1", "P1t"), **{w: (f"R{w}", f"P{w}", f"P{w}t") for w in NARROW}}  # contrastive; autoencoder at its own stop, at its twin's step
WAY = {"C": "average", "A": "both"}  # rule 2: each loss read the way stage 314 found best for it (both: side by side)
READ_HERE = tuple(k for w in NARROW for k in PAIR[w][1:])
READ_313 = ("R1", "P1", "P1t", *(PAIR[w][0] for w in NARROW))
R1_314 = {"both": 0.3016226247991903, "average": 0.32412350281310615}  # stage 314's reads of R1, average over the 192 measures
MARGIN = {"mean": .01, "lesion": .05}

_paths_313 = Z.paths


def paths(adni):
    out, a = _paths_313(adni), Path(adni)
    for w in NARROW:
        steps = {s: [int(x) for x in (a / f"stage315/stops/P{w}_s{s}.txt").read_text().split()] for s in X.SEEDS}
        for i, kind in enumerate(PAIR[w][1:]):
            out[kind] = {s: (a / f"stage315/exports/{Z.RUN.format(f'c{w}_20k_j3_aerecon5', s)}_step{steps[s][i]}.npz", steps[s][i]) for s in X.SEEDS}
    return out


# Stage 313's functions read these names in their own module. Set at import, so the split's worker processes get them too.
Z.paths = paths
Z.UNITS = {"Rstop": 512, "ae512": 512, "R1": 512, "P1": 512, **{k: w for w in NARROW for k in PAIR[w]}}
Z.ARMS = {"P1": ("P1", "R1", False, tuple(PAIR[w][1] for w in NARROW))}  # described: does a narrower autoencoder keep P1's own part?
for _w in NARROW:
    _c, _a, _t = PAIR[_w]
    Z.ARMS.update({_c: (_c, _a, True, ()), _a: (_a, _c, True, ()), _c + "t": (_c, _t, True, ()), _t: (_t, _c, True, ())})
Z.COPIES = {k: (1, .5, .25, .125) for w in NARROW for k in PAIR[w][:2]}
Z.COARSE, Z.MAPPED = {}, ()


def start_worker(adni):
    Z.start_worker(adni)


def one_target(job):
    return Z.one_target(job)


def aggregate(results):
    """Stage 313's medians, intervals, differences and ratios, for this stage's arms."""
    per, out, boots, rules = {}, {}, {}, {}
    for arm, s, v, numbers, _, hyper in results:
        for name, value in numbers.items():
            per.setdefault((arm, name), {})[(s, v)] = value
        out.setdefault(arm, {}).setdefault("hyper", {})[f"{s}_{X.VIEWS[v]}"] = [list(h) for h in hyper]
    for (arm, name), vals in per.items():
        point, boot, seeds = X.over_seeds(vals)
        boots[arm, name] = (point, boot)
        out[arm][name] = {"point": point, "interval": X.interval(boot), "seeds": seeds,
                          "views": {X.VIEWS[v]: float(np.median([vals[(s, v)][0] for s in X.SEEDS])) for v in range(2)}}
    for w in NARROW:
        c, a, t = PAIR[w]
        for tag, x, y in (("own", c, a), ("twin", c + "t", t)):
            rules[f"D_{w}_{tag}"] = {"point": boots[x, "only"][0] - boots[y, "only"][0], "interval": X.interval(boots[x, "only"][1] - boots[y, "only"][1])}
        rules[f"kappa_{a}"] = dict(zip(("point", "interval"), Y.ratio(boots["P1", f"by_{a}"], boots["P1", "only"])))
    for arm in Z.ARMS:
        rules[f"o_{arm}"] = dict(zip(("point", "interval"), Y.ratio(boots[arm, "from_other_scan"], boots[arm, "only"])))
    for arm, strengths in Z.COPIES.items():
        for r in strengths:
            rules[f"left_{arm}_{r}"] = dict(zip(("point", "interval"), Y.ratio(boots[arm, f"only_copy_{r}"], boots[arm, "only"])))
    return out, rules


def split_cmd(a):
    t0 = time.time()
    log = lambda m: print(f"[{time.time() - t0:6.0f} s] {m}", flush=True)
    raw, ids = Z.load(a.adni, Z.UNITS)
    log(f"gate I: {len(raw)} kinds of code, three seeds each, {len(ids[0])} and {len(ids[1])} people in one order, at the steps named")
    del raw
    jobs = sorted(((arm, s, v) for arm in Z.ARMS for s in X.SEEDS for v in range(2)), key=lambda j: (j[0] not in Z.COPIES, not Z.ARMS[j[0]][2]))
    results = []
    with get_context("spawn").Pool(a.processes, initializer=start_worker, initargs=(str(a.adni),)) as pool:
        for r in pool.imap_unordered(one_target, jobs, chunksize=1):
            results.append(r)
            log(f"split {r[0]} seed {r[1]} {X.VIEWS[r[2]]}")
    out = {"people": [len(ids[0]), len(ids[1])]}
    out["split"], out["rules"] = aggregate(results)
    Z.save(a.out, out)
    log("SPLIT DONE")


def memory_cmd(a):
    """Stage 188's memorising on each code's top 20 components, as in stage 313."""
    import score290 as M

    codes, ids = Z.load(a.adni, READ_HERE)
    got = M.memorised({f"{k}_s{s}": c for k in READ_HERE for s, c in codes[k].items()}, READ_HERE, len(ids[0]))
    Z.save(a.out, {k: {str(s): {"drop": r["own"]["drop"], "share": r["memorised_share"]} for s, r in rows.items()} for k, rows in got.items()})
    print("MEMORY DONE", flush=True)


def curves_cmd(a):
    """Held-out rebuild loss, stopping points and gate T for the nine runs."""
    import stop313

    out = {}
    for w in NARROW:
        for s in X.SEEDS:
            run, tag = Z.RUN.format(f"c{w}_20k_j3_aerecon5", s), f"P{w}_s{s}"
            curve = stop313.curve(Path(a.adni) / f"runs/{run}/report.json", "rebuild")
            text = (Path(a.adni) / f"logs/{run}.log").read_text(errors="replace")
            first, last, stop = Z.logged(text, "recon", 50), Z.logged(text, "recon", 20000), stop313.stop(curve)
            own, twin = (int(x) for x in (Path(a.adni) / f"stage315/stops/{tag}.txt").read_text().split())
            contrastive = int((Path(a.adni) / f"stage313/stops/R{w}_s{s}.txt").read_text())
            out[tag] = {"curve": {str(k): v for k, v in curve.items()}, "stop": stop, "twin": twin, "train_first": first, "train_last": last,
                        "restarts": len(re.findall("^resumed after step", text, flags=re.M)),
                        "trained": first is not None and last is not None and last <= first / 2 and curve[stop] <= Z.HELDOUT_MAX,
                        "stop_as_exported": own == stop and twin == contrastive}
    Z.save(a.out, out)
    print("CURVES DONE", {k: (v["stop"], v["trained"]) for k, v in out.items()}, flush=True)


def reading(files, readable):
    """One model read one way: name -> (point, resamples, each run's value). Every measure's R2 is the middle of the three runs;
    'mean' averages the readable measures (stage 314's average)."""
    with np.load(files, allow_pickle=False) as d:
        names, r2, boot = [str(x) for x in d["names"]], d["r2"], d["boot"].astype(np.float64)
    keep, j = np.array([readable[x] for x in names]), names.index(Z.LESION)
    mid, mid_boot = np.median(r2, 0), np.median(boot, 0)
    return {"mean": (float(mid[keep].mean()), mid_boot[:, keep].mean(1), r2[:, keep].mean(1)), "lesion": (float(mid[j]), mid_boot[:, j], r2[:, j])}


def leads(got):
    """Rules 2 and 3 from the readings. Returns name -> {point, interval}."""
    out, d = {}, {}
    for tag, i in (("own", 1), ("twin", 2)):
        for m in MARGIN:
            for w, kinds in PAIR.items():
                c, a = got[kinds[0], WAY["C"]][m], got[kinds[i], WAY["A"]][m]
                d[w, m, tag] = (c[0] - a[0], c[1] - a[1])
                out[f"lead_{w}_{m}_{tag}"] = d[w, m, tag]
            out[f"grows_{m}_{tag}"] = tuple(d[64, m, tag][k] - d[512, m, tag][k] for k in (0, 1))
    for m in MARGIN:  # described: both losses read the same way
        for w, kinds in PAIR.items():
            for how in Z.HOW:
                out[f"same_way_{w}_{m}_{how}"] = tuple(got[kinds[0], how][m][k] - got[kinds[1], how][m][k] for k in (0, 1))
    return {k: {"point": float(p), "interval": X.interval(b)} for k, (p, b) in out.items()}


def join_cmd(a):
    parts, first = Path(a.parts), Path(a.adni) / "stage313/score/parts"
    out = {k: json.loads((parts / f"{k}.json").read_text()) for k in ("curves", "split", "memory")}
    ref = json.loads((Path(a.adni) / "stage281/score.json").read_text())["freesurfer"]["whole"]["features"]
    readable = {f["name"]: f["image_readable_old"] for f in ref}
    got = {(k, how): reading((parts if k in READ_HERE else first) / f"read_{k}_{how}.npz", readable) for k in (*READ_313, *READ_HERE) for how in Z.HOW}
    out["reads"] = {k: {how: {m: {"point": p, "interval": X.interval(b), "runs": [float(x) for x in r]} for m, (p, b, r) in got[k, how].items()} for how in Z.HOW} for k in (*READ_313, *READ_HERE)}
    out["leads"] = leads(got)
    out["check_314"] = {how: got["R1", how]["mean"][0] - v for how, v in R1_314.items()}
    Z.save(a.out, out)
    if Z.ID_PATTERN.search(Path(a.out).read_text()):
        raise SystemExit("REFUSED: the result holds a subject ID")
    print("JOINED", flush=True)


# --- the rules (PC) --------------------------------------------------------------------------------------------------


def rule_2(d, lo, hi, margin):
    if d >= margin and lo > 0:
        return "contrastive ahead"
    return "autoencoder ahead" if d <= -margin and hi < 0 else "about even"


def rule_3(d, lo, hi, margin):
    if d >= margin and lo > 0:
        return "the contrastive lead grows"
    return "it shrinks" if d <= -margin and hi < 0 else "no clear change"


def rules(score, sim, first, out_dir):
    text = Path(score).read_text()
    sc, sm, before = json.loads(text), json.loads(Path(sim).read_text()), json.loads(Path(first).read_text())
    sp, ru, cu, le, num, show = sc["split"]["split"], sc["split"]["rules"], sc["curves"], sc["leads"], Z.num, Z.show
    trained = {512: before["gates"]["T (P1 trained)"], **{w: all(cu[f"P{w}_s{s}"]["trained"] for s in X.SEEDS) for w in NARROW}}
    gates = {"stage 313's own gates": all(before["gates"].values()), "I (same people, right steps)": sc["split"]["people"] == list(Z.PEOPLE) and all(c["stop_as_exported"] for c in cu.values()),
             "N (simulation at each width)": all(sm[str(w)]["gate_N"] for w in NARROW), "S (no subject ID)": not Z.ID_PATTERN.search(text),
             "check, stage 314's reads of the contrastive 512": max(abs(x) for x in sc["check_314"].values()) <= Z.TOL}
    lines = ["== Stage 315: two losses by four widths at 1 mm; within a width only the loss differs (rules in NOTES.md)", "",
             "Gates: " + "; ".join(f"{k} {'passes' if v else 'FAILS'}" for k, v in gates.items()) + "; T (autoencoder trained) " + ", ".join(f"{w} {'passes' if v else 'FAILS'}" for w, v in trained.items()),
             "Autoencoders read at steps (own stop; its twin's): " + "; ".join(f"{w} units " + "/".join(str(cu[f'P{w}_s{s}']['stop']) for s in X.SEEDS) + " and " + "/".join(str(cu[f'P{w}_s{s}']['twin']) for s in X.SEEDS) for w in NARROW)]
    res = {"gates": gates, "trained": trained}
    if not all(gates.values()):
        return Z.finish(lines + ["A gate fails: nothing is read."], res, out_dir)
    step = lambda a, b: a if a == b else f"depends on the step ({a} at its own stop, {b} at its twin's step)"
    res["rule_1"] = {}
    lines += ["", "RULE 1, fine detail that only one loss keeps (share of the code that only the same loss's other runs add)"]
    for w in NARROW:
        if not trained[w]:
            lines.append(f"  {w} units: not read (an autoencoder run is not trained)")
            continue
        f, line, (c, a, t) = sm[str(w)]["f"], sm[str(w)]["L"], PAIR[w]
        for who, arm, twin in (("contrastive", c, c + "t"), ("autoencoder", a, t)):
            word = {k: Y.rule_1(sp[k]["only"]["point"], sp[k]["only"]["interval"][0], sp[k]["excess"]["interval"][0], f, line) for k in (arm, twin)}
            seen, final = Y.gate_p({r: ru[f"left_{arm}_{r}"]["point"] for r in Z.COPIES[arm]}), step(word[arm], word[twin])
            claims = word[arm] in ("yes", "a trace")
            if claims and not seen[0]:
                final = f"cannot tell (it read: {final}; but the test would miss a copy in the other code)"
            res["rule_1"][f"{w} {who}"] = {"word": final, "the other code": Y.bound(*seen) if claims else None}
            lines.append(f"  {w} units, only the {who}: {final.upper()}. {show(sp[arm]['only'])} (at the twin's step {show(sp[twin]['only'])}; f {num(f, 4)}, L {num(line)}); control {show(sp[arm]['excess'], sign=True)}"
                         + (f"; left with a copy at 1, 1/2, 1/4, 1/8: {', '.join(num(ru[f'left_{arm}_{r}']['point'], 2) for r in Z.COPIES[arm])}, so the other code {Y.bound(*seen)}" if claims else ""))
    title = {"mean": "average over the 192 measures", "lesion": "lesion load"}
    res["rule_2"], res["rule_3"] = {}, {}
    for m, margin in MARGIN.items():
        lines += ["", f"RULE 2, who reads the brain better? {title[m]} (contrastive averaged; autoencoder side by side; margin {num(margin, 2)})"]
        for w in PAIR:
            if not trained[w]:
                lines.append(f"  {w} units: not read (an autoencoder run is not trained)")
                continue
            own, twin = le[f"lead_{w}_{m}_own"], le[f"lead_{w}_{m}_twin"]
            word = step(*(rule_2(q["point"], *q["interval"], margin) for q in (own, twin)))
            res["rule_2"][f"{w} {m}"] = word
            c, a = sc["reads"][PAIR[w][0]][WAY["C"]][m], sc["reads"][PAIR[w][1]][WAY["A"]][m]
            lines.append(f"  {w} units: {word.upper()}. {num(c['point'])} against {num(a['point'])}, {show(own, sign=True)}; at the twin's step {show(twin, sign=True)}")
        words = [res["rule_2"].get(f"{w} {m}") for w in PAIR]
        res["rule_2"][f"steady {m}"] = words[0] if len(set(words)) == 1 and words[0] in ("contrastive ahead", "autoencoder ahead") else "no steady lead"
        lines.append(f"  at every width: {res['rule_2'][f'steady {m}'].upper()}")
        if trained[64] and trained[512]:
            own, twin = le[f"grows_{m}_own"], le[f"grows_{m}_twin"]
            res["rule_3"][m] = step(*(rule_3(q["point"], *q["interval"], margin) for q in (own, twin)))
            lines.append(f"RULE 3, does the loss matter more in a narrow code? {title[m]}: {res['rule_3'][m].upper()}. 64 units minus 512: {show(own, sign=True)}; at the twin's step {show(twin, sign=True)}")
    lines += ["", "DESCRIBED (no rule)", "Reads, each model, T1 | FLAIR | side by side | averaged: the 192 measures; lesion load"]
    for w, kinds in PAIR.items():
        for who, k in zip(("contrastive", "autoencoder", "autoencoder at its twin's step"), kinds):
            q = sc["reads"][k]
            lines.append(f"  {w} {who}: " + "; ".join(" | ".join(num(q[h][m]["point"]) for h in Z.HOW) for m in MARGIN))
    for m in MARGIN:
        for h in Z.HOW:
            lines.append(f"  contrastive minus autoencoder, both read as {h}, {title[m]}: " + "; ".join(f"{w} {show(le[f'same_way_{w}_{m}_{h}'], sign=True)}" for w in PAIR))
    lines.append("Split: predicted by the 2 mm codes | the other loss adds | only its own | from the other scan | run to run")
    for w in NARROW:
        for who, k in zip(("contrastive", "autoencoder"), PAIR[w]):
            q = sp[k]
            lines.append(f"  {w} {who}: {num(q['coarse']['point'])} | {num(q['other']['point'])} | {show(q['only'])} | {num(q['from_other_scan']['point'])} | {num(q['rest']['point'])}")
        lines.append(f"  {w}: own detail, contrastive minus autoencoder {show(ru[f'D_{w}_own'], sign=True)}; at the twin's step {show(ru[f'D_{w}_twin'], sign=True)}")
    lines.append(f"P1's own part ({show(sp['P1']['only'])}) found in a narrower autoencoder: " + "; ".join(f"{w} units {show(ru[f'kappa_P{w}'], 2)}" for w in NARROW))
    lines.append("Held-out rebuild loss at the stop: " + "; ".join(f"{w} " + "/".join(num(cu[f'P{w}_s{s}']['curve'][str(cu[f'P{w}_s{s}']['stop'])], 4) for s in X.SEEDS) for w in NARROW))
    lines.append("Memorising (own part's drop, seeds 42/1/2): " + "; ".join(f"{k} " + "/".join(num(sc["memory"][k][str(s)]["drop"]) for s in X.SEEDS) for k in READ_HERE))
    return Z.finish(lines, res, out_dir)


def main():
    if sys.argv[1] == "rules":
        import argparse

        p = argparse.ArgumentParser()
        p.add_argument("cmd")
        p.add_argument("score")
        for flag in ("--sim", "--first"):
            p.add_argument(flag, required=True)
        p.add_argument("--dir")
        a = p.parse_args()
        return rules(a.score, a.sim, a.first, a.dir or Path(a.score).parent)
    Z.split_cmd, Z.memory_cmd, Z.curves_cmd, Z.join_cmd = split_cmd, memory_cmd, curves_cmd, join_cmd  # stage 313's command line, this stage's commands
    if sys.argv[1] == "gap":
        raise SystemExit("not in this stage")
    Z.main()


if __name__ == "__main__":
    main()
