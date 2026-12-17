"""Stage 251 (rules in causal/stage251/NOTES.md, written 17 Dec before this code or any run): does the loss or the
network carry the 2 mm autoencoder's 512-unit anatomy lead on ADNI? E512 (the InfoNCE) and P512 (reconstruction alone),
each on the autoencoder's encoder at 512 units on C's pipeline, against stage 150's c512 and stage 175's ae512, read with
stage 187's FreeSurfer readout: stage 228's anatomy(), the same calls in the same order, with the codes changed and each
seed's M added. The gap G = M(ae512) − M(c512) splits into Δ_net = M(E512) − M(c512), Δ_loss = M(P512) − M(E512) and
Δ_pipe = M(ae512) − M(P512), which add up to it.

  python score251.py score OUT --adni DIR --bank2 DIR --anchors CSV --freesurfer CSV --manifest CSV    # cluster, CPU
  python score251.py rules SCORE --finals TXT [--summary TXT]                                           # PC

Run with PYTHONPATH=<stage251>:<stage187>[:<stage90>]:out/burden_feasibility_20261102:out/regional_pilot_20261028/shim:.
Everything written is an aggregate over subjects.
"""

import argparse
import json
import re
from pathlib import Path

import numpy as np

SEEDS = (42, 1, 2)
VIEWS = ("T1", "FLAIR")
TAGS = {"E512": "aeenc", "P512": "aerecon"}
RUN_NAME = {x: f"adni_n4_96_codebatch_predict0_c512_20k_j3_{t}_s{{}}" for x, t in TAGS.items()}
RUNS = {
    "c512": "stage150/c512/exports/adni_n4_96_codebatch_predict1_c512_20k_j3_s{}.npz",  # stage 150 (A100)
    "ae512": "stage175/ae96_u512_s{}/trained.npz",  # stage 175 (A100)
    **{x: f"stage251/exports/{RUN_NAME[x]}.npz" for x in TAGS},
    **{f"{x}_10k": f"stage251/exports_10k/{RUN_NAME[x]}_step10k.npz" for x in TAGS},  # described
    "P512_best": f"stage251/exports_best/{RUN_NAME['P512']}_best.npz",  # described
    "U512": f"stage251/exports_untrained/{RUN_NAME['E512']}_untrained.npz",  # described: E512's and P512's start
    "ae512_untrained": "stage175/ae96_u512_s{}/untrained.npz",  # described
}
SIDES = tuple(RUNS)
ARMS = ("E512", "P512")
REFS = ("c512", "ae512")
PIECES = {"net": ("E512", "c512"), "loss": ("P512", "E512"), "pipe": ("ae512", "P512")}
GAP = ("ae512", "c512")
DESCRIBED = (("E512_10k", "E512"), ("P512_10k", "P512"), ("P512_best", "P512"), ("E512", "U512"),
             ("ae512", "ae512_untrained"))
TABLES = ("whole", "own")
SPLITS = ("heldout", "all")
GATE_R = {  # stage 187's M (causal/stage187/score.json), seeds 42, 1, 2
    ("whole", "heldout"): {"c512": 0.181832, "ae512": 0.240432},
    ("own", "heldout"): {"c512": 0.118369, "ae512": 0.184586},
    ("whole", "all"): {"c512": 0.198875, "ae512": 0.259399},
    ("own", "all"): {"c512": 0.157863, "ae512": 0.228235},
}
GATE_R_TOL = 0.002
MIN_SEEDS = 2  # gate T
GATE_L = 0.5  # the trained loss's 50-step average at step 20,000 at most half its first logged value (step 50)
TRAINED_TERM = {"E512": "global", "P512": "recon"}
CARRY, NONE, NONE_INTERVAL = 0.03, 0.01, 0.03  # stage 187's SHIFT, LEVEL and LEVEL_INTERVAL
LAST, MIDDLE = 20000, 10000
NAMES = {"net": "the network", "loss": "the loss", "pipe": "the pipeline"}
DEFINITIONS = {
    "net": "Δ_net = M(E512) − M(c512)",
    "loss": "Δ_loss = M(P512) − M(E512)",
    "pipe": "Δ_pipe = M(ae512) − M(P512)",
}
CONSEQUENCE = {  # NOTES.md, "Reading (fixed before results)"
    "net": ("the network: InfoNCE on a layout-keeping encoder keeps anatomy that C's network drops at width; the wide "
            "comparison of stages 175 and 187 compared networks, not only objectives. Fix: the autoencoder's encoder "
            "becomes the ADNI contrastive encoder at width, once E512's seed agreement and memorisation are read. Next: "
            "where C's network drops it, without training (c512's 24³ map averaged to 6³, its 448 pooled values, its 100 "
            "hidden units and its code, each cut to the same number of principal components, the same readout); the "
            "prediction term's share (c512 with --predict-weight 0) only if the layers do not settle it"),
    "loss": ("the loss: on one network and one pipeline, reconstruction keeps anatomy that InfoNCE drops at width; the "
             "objective reading of the wide gap stands, now on matched networks. Fix: a split code, InfoNCE units for "
             "what T1 and FLAIR share plus units per scan trained to rebuild it"),
    "pipe": ("the pipeline: C's pipeline costs the autoencoder's own network and loss anatomy at width. Next: which part, "
             "from stage 228's ablations at 512 units (no moves; no residual channel) and the kept checkpoints (the "
             "stopping); the fix is to change that part"),
}
SPREAD = ("no piece named: the gap is spread, and no single change closes it. ADNI's width comparison is between two "
          "systems, and the claims are worded that way. For ADNI anatomy in the meantime: ae512")


def side_of(label):
    return label.rsplit("_s", 1)[0]


def paths(root):
    root = Path(root)
    return {f"{side}_s{s}": root / RUNS[side].format(s) for side in SIDES for s in SEEDS}


def summary(point, samples):
    lo, hi = np.percentile(samples, [2.5, 97.5])
    return {"point": float(point), "lo": float(lo), "hi": float(hi)}


def seed_m(r2, label, readable):
    """One seed's M: its view-averaged R2, averaged over the readable measures."""
    return float(np.mean([r2[label][v]["kernel"] for v in VIEWS], axis=0)[readable].mean())


def arm_stats(r2, boot, r2h, booth, readable):
    """M per side (width.per_measure: the seeds' median of the view-averaged R2), all subjects and held-out subjects, as
    stage 228's arm_stats; each seed's M; the pieces, G and the described differences, each paired over the shared
    resamples."""
    import width as W

    out = {"readable": int(readable.sum()), "M": {}, "seeds": {}, "pieces": {}, "G": {}, "described": {}}
    per = {}
    for side in SIDES:
        labs = [f"{side}_s{s}" for s in SEEDS if f"{side}_s{s}" in r2]
        if not labs:
            continue
        per[side] = (W.per_measure(r2, boot, labs), W.per_measure(r2h, booth, labs))
        (p, s), (q, t) = per[side]
        out["M"][side] = {"seeds": len(labs), "all": summary(p[readable].mean(), s[:, readable].mean(1)),
                          "heldout": summary(q[readable].mean(), t[:, readable].mean(1))}
        for lab in labs:
            out["seeds"][lab] = {"all": seed_m(r2, lab, readable), "heldout": seed_m(r2h, lab, readable)}

    def diff(x, y):
        blk = {}
        for i, key in enumerate(("all", "heldout")):
            d, ds = per[x][i][0] - per[y][i][0], per[x][i][1] - per[y][i][1]
            blk[key] = summary(d[readable].mean(), ds[:, readable].mean(1))
        return blk

    for name, (x, y) in PIECES.items():
        if x in per and y in per:
            out["pieces"][name] = diff(x, y)
    if all(x in per for x in GAP):
        out["G"] = diff(*GAP)
    for x, y in DESCRIBED:
        if x in per and y in per:
            out["described"][f"{x}-{y}"] = diff(x, y)
    return out


def anatomy(codes, a):
    """Stage 187's readout (cross-fitted K' over the subjects with FreeSurfer anchors): stage 228's anatomy(), the same
    calls in the same order, with arm_stats adding each seed's M and the pieces."""
    import adni_anchors as A
    import code_to_code as T
    import own_parts as O
    import retrain as RT
    import shared_measures as SM
    import width as W

    reps, ids = A.representations(codes, {}, [], a.bank2)
    values, near, _ = A.load_anchors(a.anchors, manifest=a.manifest)
    main = {s for s in values if s in near}
    raw, cols, _ = SM.raw_measures(a.anchors, a.freesurfer)
    names, rows_tr, rows_he, x_tr, x_he, _, _ = O.table(raw, cols, ids[0], ids[1], main)
    n_tr, n = len(rows_tr), len(rows_tr) + len(rows_he)
    folds, idx, idx_he = T.fold_list(n), A.boot_indices(n, seed=181), A.boot_indices(n - n_tr, seed=181)
    out = {"subjects": {"train": n_tr, "heldout": n - n_tr}, "measures": len(names)}
    for k in (0, W.RULE_K):
        y_tr, y_he, _, _ = O.own(x_tr, x_he, k)
        y = np.vstack([y_tr, y_he])
        r2, boot, r2h, booth = RT.read(reps, rows_tr, rows_he, y, folds, idx, idx_he)
        readable = np.maximum(r2["image"]["T1"]["kernel"], r2["image"]["FLAIR"]["kernel"]) >= W.READABLE
        key = "whole" if k == 0 else "own"
        out[key] = arm_stats(r2, boot, r2h, booth, readable)
        print(f"anatomy {key}: {out[key]['readable']} readable; M held out "
              f"{json.dumps({x: round(m['heldout']['point'], 4) for x, m in out[key]['M'].items()})}", flush=True)
    return out


def score(out, a):
    found = paths(a.adni)
    codes = {k: str(p) for k, p in found.items() if p.exists()}
    missing = sorted(k for k, p in found.items() if not p.exists())
    print(f"loaded {sorted(codes)}; missing {missing}", flush=True)
    result = {"loaded": sorted(codes), "missing": missing}
    Path(out).write_text(json.dumps(result, indent=1))
    result["anatomy"] = anatomy(codes, a)
    Path(out).write_text(json.dumps(result, indent=1))
    print(f"SCORE {out}", flush=True)


# --- the rules (PC) ----------------------------------------------------------------------------------------------------

TOP1 = re.compile(r"^step +(\d+) val top-1 ([0-9.]+) \(train ([0-9.]+)\).*held-out loss ([0-9.]+)")
RECON = re.compile(r"^step +(\d+) held-out reconstruction loss ([0-9.]+)")
TRAIN_LOSS = re.compile(r"^step +(\d+) ((?:[a-z_]+ [0-9.]+ )+)[0-9.]+s/step")
AE_VAL = re.compile(r"validation t1 ([0-9.]+) flair ([0-9.]+)")
BEST = re.compile(r"best held-out reconstruction at step (\d+)")
GPU = re.compile(r"^gpu (.+)$")


def finals_of(text):
    """The job's finals.txt ("RUN: line") -> {run: {step: {...}}}, with ae512's best validation losses, P512's best
    held-out step and each job's GPU."""
    out = {}
    for line in text.splitlines():
        if ": " not in line:
            continue
        run, rest = line.split(": ", 1)
        rec = out.setdefault(run, {})
        if m := TOP1.match(rest):
            rec.setdefault(int(m[1]), {}).update(top1_new=float(m[2]), top1_train=float(m[3]), heldout=float(m[4]))
        elif m := RECON.match(rest):
            rec.setdefault(int(m[1]), {})["recon"] = float(m[2])
        elif m := TRAIN_LOSS.match(rest):
            words = m[2].split()
            rec.setdefault(int(m[1]), {})["train"] = {words[i]: float(words[i + 1]) for i in range(0, len(words), 2)}
        elif m := AE_VAL.search(rest):
            rec["ae_validation"] = {"t1": float(m[1]), "flair": float(m[2])}
        elif m := BEST.search(rest):
            rec["best_step"] = int(m[1])
        elif m := GPU.match(rest):
            rec["gpu"] = m[1].strip()
    return out


def gate_l(finals, loaded):
    """Per exported seed of E512 and P512: whether it trained (NOTES.md gate L), with the numbers."""
    out = {x: {} for x in ARMS}
    for x in ARMS:
        term = TRAINED_TERM[x]
        for s in SEEDS:
            if f"{x}_s{s}" not in loaded:
                continue
            run = RUN_NAME[x].format(s)
            rec = finals.get(run, {})
            logged = sorted(k for k, v in rec.items() if isinstance(k, int) and term in v.get("train", {}))
            first = rec[logged[0]]["train"][term] if logged else None
            last = rec.get(LAST, {}).get("train", {}).get(term)
            ok = first is not None and last is not None and logged[0] < LAST and last <= GATE_L * first
            out[x][run] = {"term": term, "first_step": logged[0] if logged else None, "first": first, "last": last,
                           "passes": bool(ok)}
    return out


def gate_l_text(run, r):
    seed = run.rsplit("_", 1)[1]
    name = "InfoNCE" if r["term"] == "global" else "reconstruction"
    if r["first"] is None or r["last"] is None:
        return f"{seed} missing"
    return f"{seed} training {name} {r['first']:.3f} → {r['last']:.3f}"


def separated(first, second):
    """Every seed of the first code above every seed of the second."""
    return bool(first) and bool(second) and min(first) > max(second)


def verdict(d, first, second):
    """One piece on one table, held out (NOTES.md): d its summary; first and second the two codes' per-seed M."""
    if d["point"] >= CARRY and d["lo"] > 0 and separated(first, second):
        return "carries"
    if abs(d["point"]) <= NONE and d["lo"] >= -NONE_INTERVAL and d["hi"] <= NONE_INTERVAL:
        return "none"
    if d["point"] <= -CARRY and d["hi"] < 0 and separated(second, first):
        return "reverses"
    return "part"


def reading(verdicts):
    """The pieces read together (NOTES.md, fixed before results): verdicts is {piece: {table: verdict}}. A piece is
    named if it carries on both tables; each named piece's consequence follows; with none named the gap is spread. A
    piece that reverses on both tables, or carries on one table only, is described."""
    named = [p for p in PIECES if all(verdicts[p][t] == "carries" for t in TABLES)]
    lines = [CONSEQUENCE[p] for p in named] or [SPREAD]
    for p in PIECES:
        if all(verdicts[p][t] == "reverses" for t in TABLES):
            lines.append(f"{NAMES[p]} reverses on both tables (described)")
        elif p not in named:
            one = [t for t in TABLES if verdicts[p][t] == "carries"]
            if one:
                lines.append(f"{NAMES[p]} carries on the {one[0]} table only (described)")
    return {"named": named, "lines": lines}


def fmt(s):
    return f"{s['point']:+.4f} [{s['lo']:+.4f}, {s['hi']:+.4f}]"


def fmt_m(s):
    return f"{s['point']:.4f} ({s['lo']:.3f}–{s['hi']:.3f})"


WIDTH20 = (("E-C", "E − C, InfoNCE on the autoencoder's encoder against C (the network)"),
           ("A-C", "A − C, reconstruction alone on C's network"))


def width_trend(causal=Path(__file__).resolve().parent.parent):
    """Described, for the trend with width (not matched): stage 222's E and A at 20 units against C, and stage 187's
    ae20 − c20 (points only), from their saved scores."""
    lines = []
    s222, s187 = causal / "stage222" / "score.json", causal / "stage187" / "score.json"
    if s222.exists():
        an = json.loads(s222.read_text())["anatomy"]
        for key, name in WIDTH20:
            lines.append(f"   20 units, stage 222 (not matched), {name}: " + "; ".join(
                f"{t} held out {fmt(an[t]['delta'][key]['heldout'])}, all {fmt(an[t]['delta'][key]['all'])}"
                for t in TABLES))
    if s187.exists():
        sc = json.loads(s187.read_text())
        lines.append("   20 units, stage 187, ae20 − c20 (the gap at 20 units; points): " + "; ".join(
            f"{t} held out {sc[f'{t}_heldout']['M']['ae20']['point'] - sc[f'{t}_heldout']['M']['c20']['point']:+.4f}, "
            f"all {sc[t]['M']['ae20']['point'] - sc[t]['M']['c20']['point']:+.4f}" for t in TABLES))
    return lines


def seed_values(an, table, side, split="heldout"):
    return [v[split] for k, v in an[table]["seeds"].items() if side_of(k) == side]


def rules(score_path, finals_path, summary_path=None):
    sc = json.loads(Path(score_path).read_text())
    finals = finals_of(Path(finals_path).read_text()) if finals_path and Path(finals_path).exists() else {}
    an, loaded = sc["anatomy"], sc["loaded"]
    seeds = {side: sum(side_of(k) == side for k in loaded) for side in SIDES}
    lines = ["Stage 251: does the loss or the network carry the wide autoencoder's anatomy lead on ADNI? (rules in "
             "causal/stage251/NOTES.md)",
             f"subjects: {an['subjects']}; readable measures: whole {an['whole']['readable']}, own "
             f"{an['own']['readable']}; missing exports: {', '.join(sc['missing']) or 'none'}",
             f"seeds loaded: {seeds}", ""]
    v = {}
    got = {f"{t} {s}": {x: an[t]["M"].get(x, {}).get(s, {}).get("point") for x in REFS} for (t, s) in GATE_R}
    gate_r = all(got[f"{t} {s}"][x] is not None and abs(got[f"{t} {s}"][x] - want) <= GATE_R_TOL
                 for (t, s), refs in GATE_R.items() for x, want in refs.items())
    gate_t = {x: seeds[x] >= MIN_SEEDS for x in (*ARMS, *REFS)}
    gl = gate_l(finals, loaded)
    gate_lx = {x: bool(gl[x]) and all(r["passes"] for r in gl[x].values()) for x in ARMS}
    gates_pass = gate_r and all(gate_t.values()) and all(gate_lx.values())
    v["gates"] = {"R": gate_r, "R_values": got, "T": gate_t, "L": gate_lx, "L_detail": gl}
    lines += [
        f"gate R (stage 187's M for c512 and ae512, within {GATE_R_TOL}): {'passes' if gate_r else 'FAILS'} ("
        + "; ".join(f"{k}: " + ", ".join(f"{x} {'missing' if val is None else f'{val:.6f}'} (stage 187 "
                                           f"{GATE_R[tuple(k.split())][x]:.6f})" for x, val in vals.items())
                    for k, vals in got.items()) + ")",
        "gate T (at least two seeds): " + ", ".join(f"{x} {'passes' if ok else 'FAILS'}" for x, ok in gate_t.items()),
        "gate L (each arm trained): " + "; ".join(
            f"{x} {'passes' if gate_lx[x] else 'FAILS'} (" + ", ".join(gate_l_text(run, r) for run, r in gl[x].items())
            + ")" for x in ARMS),
        ""]
    if all(an[t]["G"] for t in TABLES):
        lines.append("G = M(ae512) − M(c512), held out: " + "; ".join(
            f"{t} {fmt(an[t]['G']['heldout'])}" for t in TABLES))
    two = [x for x in (*ARMS, *REFS) if seeds[x] == 2]
    if two:
        lines.append(f"with two seeds in {', '.join(two)}, a seed condition involving it has probability 1/10 under "
                     "exchangeable seeds (1/20 with three against three)")
    if not gates_pass:
        lines.append("NOT READ: a gate fails")
        v["reading"] = {"named": [], "lines": ["not read (a gate fails)"]}
    else:
        verdicts = {}
        lines.append("PIECES (held out; carries: Δ ≥ .03, interval above 0, every seed of the first code above every "
                     "seed of the second; none: |Δ| ≤ .01, interval within ±.03; reverses: the mirror of carries; part: "
                     "anything else):")
        for p, (x, y) in PIECES.items():
            verdicts[p] = {}
            for t in TABLES:
                d = an[t]["pieces"][p]["heldout"]
                fx, fy = seed_values(an, t, x), seed_values(an, t, y)
                verdicts[p][t] = verdict(d, fx, fy)
                lines.append(f"   {DEFINITIONS[p]}, {t}: {fmt(d)} → {verdicts[p][t].upper()}; seeds {x} "
                             + " ".join(f"{m:.4f}" for m in sorted(fx)) + f" | {y} "
                             + " ".join(f"{m:.4f}" for m in sorted(fy)))
        v["pieces"] = {p: {t: {"verdict": verdicts[p][t], "d": an[t]["pieces"][p]["heldout"]} for t in TABLES}
                       for p in PIECES}
        v["reading"] = reading(verdicts)
        lines += ["", "READING: " + "; ".join(NAMES[p] for p in v["reading"]["named"]).upper()
                  if v["reading"]["named"] else "READING: NO PIECE NAMED (THE GAP IS SPREAD)"]
        lines += [f"   {x}" for x in v["reading"]["lines"]]
    lines += ["", "described:"]
    for t in TABLES:
        m = an[t]["M"]
        lines.append(f"   M, {t} ({an[t]['readable']} measures), held out | all: " + "; ".join(
            f"{x} {fmt_m(s['heldout'])} | {s['all']['point']:.4f}" for x, s in m.items()))
        if an[t]["pieces"]:
            lines.append(f"   pieces, {t}, all 982 subjects: " + "; ".join(
                f"{DEFINITIONS[p].split(' =')[0]} {fmt(an[t]['pieces'][p]['all'])}" for p in an[t]["pieces"])
                + (f"; G {fmt(an[t]['G']['all'])}" if an[t]["G"] else ""))
        lines.append(f"   each seed's M, {t}, held out | all: " + "; ".join(
            f"{k} {s['heldout']:.4f} | {s['all']:.4f}" for k, s in an[t]["seeds"].items()))
        for key, d in an[t]["described"].items():
            x, y = key.split("-")
            lines.append(f"   {x} − {y}, {t}: held out {fmt(d['heldout'])}; all {fmt(d['all'])}")
    lines += width_trend()
    if finals:
        lines.append("   logs (step: top-1 new / training, held-out InfoNCE; held-out reconstruction; training terms):")
        for run, rec in finals.items():
            if "ae_validation" in rec:
                lines.append(f"      {run}: best validation loss T1 {rec['ae_validation']['t1']:.5f} FLAIR "
                             f"{rec['ae_validation']['flair']:.5f}")
                continue
            if "gpu" in rec:
                lines.append(f"      {run}: gpu {rec['gpu']}")
            for step in sorted(k for k in rec if isinstance(k, int)):
                r = rec[step]
                parts = []
                if "top1_new" in r:
                    parts.append(f"top-1 {r['top1_new']:.3f} / {r['top1_train']:.3f}, held-out {r['heldout']:.3f}")
                if "recon" in r:
                    parts.append(f"held-out reconstruction {r['recon']:.5f}")
                if "train" in r:
                    parts.append(" ".join(f"{k} {x:.3f}" for k, x in r["train"].items()))
                lines.append(f"      {run} step {step}: " + "; ".join(parts))
            if "best_step" in rec:
                lines.append(f"      {run}: best held-out reconstruction at step {rec['best_step']}")
    text = "\n".join(lines) + "\n"
    print(text, end="")
    if summary_path:
        Path(summary_path).write_text(text)
        Path(summary_path).with_suffix(".json").write_text(json.dumps(v, indent=1))
    return v


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("score")
    s.add_argument("out")
    for name in ("adni", "bank2", "anchors", "freesurfer", "manifest"):
        s.add_argument(f"--{name}", required=True)
    r = sub.add_parser("rules")
    r.add_argument("score")
    r.add_argument("--finals")
    r.add_argument("--summary")
    a = ap.parse_args()
    if a.cmd == "score":
        score(a.out, a)
    else:
        rules(a.score, a.finals, a.summary)


if __name__ == "__main__":
    main()
