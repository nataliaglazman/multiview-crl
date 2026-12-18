"""Stage 260, parts L and W (rules and amendments A1, A2 in causal/stage260/NOTES.md, written 18 Dec before this code or
any part L or W result): stage 187's M, held out, for c512's and E512's layers cut to 100 components (part L, from
layers260.py), and for stage 251's four codes (part W), each read twice: by stage 187's reader as it is (old) and with
its grids widened (wide), every fit's chosen settings counted. The wide reader reads over the old reader's readable
measures (A2).

  python score260.py score OUT --adni DIR --bank2 DIR --anchors CSV --freesurfer CSV --manifest CSV   # cluster, CPU
  python score260.py rules SCORE [--summary TXT] [--json JSON]                                         # PC

Run with PYTHONPATH=<stage260>:<stage251>:<stage187>:<stage90>:<root>:shim:. Everything written is an aggregate.
"""

import argparse
import json
from pathlib import Path

import numpy as np

import score251 as P251

SEEDS = (42, 1, 2)
VIEWS = ("T1", "FLAIR")
TABLES = ("whole", "own")
READERS = ("old", "wide")
LAYER_SIDES = ("Cmap100", "Cpool100", "Chidden100", "Ccode100", "Cfull", "Emap100", "Ecode100", "Efull")
CODE_SIDES = ("c512", "E512", "P512", "ae512")
SIDES = LAYER_SIDES + CODE_SIDES
PIECES_L = {  # first minus second, held out
    "rank": ("Ecode100", "Ccode100"),
    "maps": ("Emap100", "Cmap100"),
    "pool": ("Cmap100", "Cpool100"),
    "head": ("Cpool100", "Chidden100"),
}
REST_L = {"Eout": ("Ecode100", "Emap100"), "Cout": ("Chidden100", "Ccode100")}  # described, completing the sum
PIECES_W = P251.PIECES  # net, loss, pipe
DESCRIBED = {"full-100 E": ("E512", "Ecode100"), "full-100 c": ("c512", "Ccode100"), "recomputed-export c": ("Cfull", "c512"),
             "recomputed-export E": ("Efull", "E512")}
NAMED = ("maps", "pool", "head")
NAMES = {"rank": "Δ_rank", "maps": "the maps", "pool": "the pooling", "head": "the hidden layer"}
CONSEQUENCE = {  # NOTES.md, "Reading (fixed before results)"
    "pool": ("the pooling: TailCode's whole-map and tail means drop anatomy that C's map holds. Fix: a readout of the "
             "map that keeps its layout; the autoencoder's encoder is one (part S decides whether it is adopted)"),
    "head": ("the hidden layer: the 100 hidden units drop what the 448 pooled values hold at equal rank. Fix: widen the "
             "hidden layer"),
    "maps": ("the maps: C's map already holds less at equal rank; it is trained through TailCode and with the "
             "prediction term. Next: stage 251's step, c512 retrained with --predict-weight 0 (training, rules then)"),
}
CAP = ("the cap: at equal rank E512 reads like c512, so what c512 lacks lies beyond 100 dimensions (or in how the reader "
       "weighs a code at full width). Fix: widen C's hidden layer. Next: C with a wider hidden layer, a training stage")
SPREAD = "Δ_rank carries and no piece is named: spread over C's layers (described)"
GATE_R = {"whole": {"Cfull": 0.181832, "Efull": 0.227639}, "own": {"Cfull": 0.118369, "Efull": 0.187444}}  # A1
GATE_R_TOL = 0.002
GATE_O = {  # stage 251's held-out M (causal/stage251/score.json)
    "whole": {"c512": 0.181832, "E512": 0.227639, "P512": 0.231348, "ae512": 0.240432},
    "own": {"c512": 0.118369, "E512": 0.187444, "P512": 0.187568, "ae512": 0.184586},
}
GATE_O_TOL = 0.0005
WORDS_251 = {"net": "carries", "loss": "none", "pipe": "none"}  # stage 251's words, both tables
GRIDS = {
    "old": {"gammas": (0.25, 0.5, 1.0), "alphas": (0.01, 0.1, 1.0), "ridge": tuple(np.logspace(-3, 3, 13))},
    "wide": {"gammas": (1 / 16, 1 / 8, 1 / 4, 1 / 2, 1.0, 2.0, 4.0), "alphas": (1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0),
             "ridge": tuple(np.logspace(-3, 5, 17))},
}
CURRENT = {"label": None}
RECORD = {}


def paths(root):
    root = Path(root)
    out = {f"{side}_s{s}": root / "stage260" / "layers" / f"{side}_s{s}.npz" for side in LAYER_SIDES for s in SEEDS}
    out.update({f"{side}_s{s}": root / P251.RUNS[side].format(s) for side in CODE_SIDES for s in SEEDS})
    return out


# --- the reader: stage 187's, its grids given, its choices counted ---------------------------------------------------


def kprime_columns(kern, y, ridge_alphas):
    """recross.kprime_columns with the ridge stage's penalties given; also each column's kernel setting (index into
    the gammas x alphas order) and its ridge-stage penalty."""
    from sklearn.linear_model import RidgeCV

    x_tr, x_te = kern.design_train[:, 1:], kern.design_test[:, 1:]
    first = RidgeCV(alphas=ridge_alphas, alpha_per_target=True).fit(x_tr, y)
    resid = y - np.asarray(first.predict(x_tr)).reshape(y.shape)
    settings, errs = [], []
    for g, (lam, vec, _) in kern.kernels.items():
        proj, sq = vec.T @ resid, vec**2
        for a in kern.alphas:
            shrink = lam / (lam + a)
            loo = (resid - vec @ (shrink[:, None] * proj)) / (1 - sq @ shrink)[:, None]
            settings.append((g, a))
            errs.append((loo**2).sum(0))
    best = np.argmin(np.array(errs), axis=0)
    out = np.asarray(first.predict(x_te)).reshape(len(x_te), y.shape[1]).copy()
    for i in np.unique(best):
        cols = np.where(best == i)[0]
        g, a = settings[i]
        lam, vec, k_test = kern.kernels[g]
        beta = vec @ ((vec.T @ resid[:, cols]) / (lam + a)[:, None])
        out[:, cols] += k_test @ beta
    return out, best, np.broadcast_to(np.asarray(first.alpha_, dtype=float), (y.shape[1],))


def grid_index(values, grid):
    return np.abs(np.log(np.asarray(values, dtype=float))[:, None] - np.log(np.asarray(grid))[None, :]).argmin(1)


def note(grid, best, first_alpha, linear_alpha):
    rec = RECORD.setdefault(CURRENT["label"], {
        "setting": np.zeros(len(grid["gammas"]) * len(grid["alphas"]), dtype=np.int64),
        "first": np.zeros(len(grid["ridge"]), dtype=np.int64), "linear": np.zeros(len(grid["ridge"]), dtype=np.int64)})
    rec["setting"] += np.bincount(best, minlength=len(rec["setting"]))
    rec["first"] += np.bincount(grid_index(first_alpha, grid["ridge"]), minlength=len(grid["ridge"]))
    rec["linear"] += np.bincount(grid_index(linear_alpha, grid["ridge"]), minlength=len(grid["ridge"]))


def make_predict_k(grid):
    """recross.predict_k with the grid given (the old grid gives recross.predict_k exactly), counting its choices."""

    def predict_k(x_train, x_held, y_train):
        import panel_check
        from sklearn.linear_model import RidgeCV

        mean, sd = x_train.mean(0), x_train.std(0) + 1e-12
        ridge = RidgeCV(alphas=grid["ridge"], alpha_per_target=True).fit((x_train - mean) / sd, y_train)
        kern = panel_check.LooKernel(x_train, x_held, gammas=grid["gammas"], alphas=grid["alphas"])
        linear = np.asarray(ridge.predict((x_held - mean) / sd)).reshape(len(x_held), y_train.shape[1])
        kernel, best, first_alpha = kprime_columns(kern, y_train, grid["ridge"])
        note(grid, best, first_alpha, np.broadcast_to(np.asarray(ridge.alpha_, dtype=float), (y_train.shape[1],)))
        return {"linear": linear, "kernel": kernel}

    return predict_k


def read(reps, rows_tr, rows_he, y, folds, idx, idx_he):
    """retrain.read (stage 185's cross-fitted readout), with the representation being read noted for the counts."""
    import adni_anchors as A
    import code_to_code as T
    import recross as RC

    n_tr = len(rows_tr)
    r2, boot, r2h, booth = {}, {}, {}, {}
    for label, rep in reps.items():
        CURRENT["label"] = label
        for v, view in enumerate(VIEWS):
            x = np.concatenate([np.asarray(rep[3][v], dtype=np.float64)[rows_tr],
                                np.asarray(rep[4][v], dtype=np.float64)[rows_he]])
            _, pred = RC.cross_predict(x, y, folds, standardize_y=False)
            r2.setdefault(label, {})[view] = {ro: A.r2(y, pred[ro]) for ro in T.READOUTS}
            boot[(label, view)] = A.boot_r2(y, pred["kernel"], idx)
            r2h.setdefault(label, {})[view] = {"kernel": A.r2(y[n_tr:], pred["kernel"][n_tr:])}
            booth[(label, view)] = A.boot_r2(y[n_tr:], pred["kernel"][n_tr:], idx_he)
    return r2, boot, r2h, booth


def settings_summary(record, grid):
    """Per representation and over all of them: the share of fits at each end of each grid."""
    ng, na = len(grid["gammas"]), len(grid["alphas"])

    def ends(rec):
        s = rec["setting"].reshape(ng, na)
        total = max(int(s.sum()), 1)
        g, a = s.sum(1), s.sum(0)
        out = {"fits": int(s.sum()), "gamma_low": g[0] / total, "gamma_high": g[-1] / total, "alpha_low": a[0] / total,
               "alpha_high": a[-1] / total}
        for stage in ("first", "linear"):
            t = max(int(rec[stage].sum()), 1)
            out[f"{stage}_low"], out[f"{stage}_high"] = rec[stage][0] / t, rec[stage][-1] / t
        return {k: float(v) if not isinstance(v, int) else v for k, v in out.items()}

    per = {label: ends(rec) for label, rec in record.items()}
    pooled = {k: sum(r[k] for r in record.values()) for k in ("setting", "first", "linear")} if record else None
    return {"per": per, "all": ends(pooled) if pooled else None}


# --- M per side and the differences (stage 251's arm_stats, with this stage's pieces) ---------------------------------


def summary(point, samples):
    lo, hi = np.percentile(samples, [2.5, 97.5])
    return {"point": float(point), "lo": float(lo), "hi": float(hi)}


def arm_stats(r2, boot, r2h, booth, readable):
    import width as W

    out = {"readable": int(readable.sum()), "M": {}, "seeds": {}, "diffs": {}}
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
            out["seeds"][lab] = {"all": P251.seed_m(r2, lab, readable), "heldout": P251.seed_m(r2h, lab, readable)}
    for name, (x, y) in {**PIECES_L, **REST_L, **PIECES_W, **DESCRIBED}.items():
        if x in per and y in per:
            blk = {}
            for i, key in enumerate(("all", "heldout")):
                d, ds = per[x][i][0] - per[y][i][0], per[x][i][1] - per[y][i][1]
                blk[key] = summary(d[readable].mean(), ds[:, readable].mean(1))
            out["diffs"][name] = blk
    return out


def anatomy(codes, a):
    """Stage 251's anatomy() (the same calls in the same order), read by both readers on each table; the readable
    measures are the old reader's (A2)."""
    import adni_anchors as A
    import code_to_code as T
    import own_parts as O
    import panel_check
    import recross as RC
    import shared_measures as SM
    import width as W

    old = GRIDS["old"]
    if (tuple(panel_check.GAMMAS) != old["gammas"] or tuple(panel_check.ALPHAS) != old["alphas"]
            or not np.allclose(A.RIDGE_ALPHAS, old["ridge"])):
        raise SystemExit("the old grid is not stage 187's reader's")
    reps, ids = A.representations(codes, {}, [], a.bank2)
    values, near, _ = A.load_anchors(a.anchors, manifest=a.manifest)
    main = {s for s in values if s in near}
    raw, cols, _ = SM.raw_measures(a.anchors, a.freesurfer)
    names, rows_tr, rows_he, x_tr, x_he, _, _ = O.table(raw, cols, ids[0], ids[1], main)
    n_tr, n = len(rows_tr), len(rows_tr) + len(rows_he)
    folds, idx, idx_he = T.fold_list(n), A.boot_indices(n, seed=181), A.boot_indices(n - n_tr, seed=181)
    out = {"subjects": {"train": n_tr, "heldout": n - n_tr}, "measures": len(names),
           **{reader: {} for reader in READERS}, "settings": {reader: {} for reader in READERS}}
    original = RC.predict_k
    try:
        for k in (0, W.RULE_K):
            y_tr, y_he, _, _ = O.own(x_tr, x_he, k)
            y = np.vstack([y_tr, y_he])
            key = "whole" if k == 0 else "own"
            readable = None
            for reader in READERS:
                RC.predict_k = make_predict_k(GRIDS[reader])
                RECORD.clear()
                r2, boot, r2h, booth = read(reps, rows_tr, rows_he, y, folds, idx, idx_he)
                if readable is None:
                    readable = np.maximum(r2["image"]["T1"]["kernel"], r2["image"]["FLAIR"]["kernel"]) >= W.READABLE
                out[reader][key] = arm_stats(r2, boot, r2h, booth, readable)
                out["settings"][reader][key] = settings_summary(RECORD, GRIDS[reader])
                print(f"anatomy {key} ({reader}): {out[reader][key]['readable']} readable; M held out "
                      f"{json.dumps({x: round(m['heldout']['point'], 4) for x, m in out[reader][key]['M'].items()})}",
                      flush=True)
    finally:
        RC.predict_k = original
    return out


def score(out, a):
    found = paths(a.adni)
    codes = {k: str(p) for k, p in found.items() if p.exists()}
    missing = sorted(k for k, p in found.items() if not p.exists())
    print(f"loaded {sorted(codes)}; missing {missing}", flush=True)
    layers = {}
    for kind in ("C", "E"):
        for s in SEEDS:
            f = Path(a.adni) / "stage260" / "layers" / f"{kind}_s{s}.json"
            if f.exists():
                layers[f"{kind}_s{s}"] = json.loads(f.read_text())
    result = {"loaded": sorted(codes), "missing": missing, "layers": layers}
    Path(out).write_text(json.dumps(result, indent=1))
    result["anatomy"] = anatomy(codes, a)
    Path(out).write_text(json.dumps(result, indent=1))
    print(f"SCORE {out}", flush=True)


# --- the rules (PC) -----------------------------------------------------------------------------------------------------


def seeds_of(stats, side):
    return [v["heldout"] for k, v in stats["seeds"].items() if k.rsplit("_s", 1)[0] == side]


def words(an, reader, pieces):
    """{piece: {table: word}} for the pieces, held out, by stage 251's verdict."""
    out = {}
    for name, (x, y) in pieces.items():
        out[name] = {}
        for t in TABLES:
            st = an[reader][t]
            d = st["diffs"].get(name, {}).get("heldout")
            out[name][t] = P251.verdict(d, seeds_of(st, x), seeds_of(st, y)) if d else "missing"
    return out


def reading_l(w):
    """Part L read together (NOTES.md, fixed before results)."""
    if all(w["rank"][t] == "none" for t in TABLES):
        return {"word": "the cap", "named": [], "lines": [CAP]}
    named = [p for p in NAMED if all(w[p][t] == "carries" for t in TABLES)]
    if named:
        return {"word": ", ".join(NAMES[p] for p in named), "named": named, "lines": [CONSEQUENCE[p] for p in named]}
    if all(w["rank"][t] == "carries" for t in TABLES):
        return {"word": "spread over C's layers", "named": [], "lines": [SPREAD]}
    return {"word": "described", "named": [], "lines": ["no rule's pattern: described"]}


def rule_w(old, wide):
    changed = [f"{p} on the {t} table: {old[p][t]} → {wide[p][t]}" for p in PIECES_W for t in TABLES
               if wide[p][t] != old[p][t]]
    return {"word": "change" if changed else "stand", "changed": changed}


def gates(sc):
    an = sc["anatomy"]
    out = {}
    lay = sc.get("layers", {})
    out["E"] = all(lay.get(f"{k}_s{s}", {}).get("gate_e", {}).get("passes", False) for k in ("C", "E") for s in SEEDS)
    out["E_detail"] = {k: v.get("gate_e") for k, v in lay.items()}
    got_r = {t: {x: an["old"][t]["M"].get(x, {}).get("heldout", {}).get("point") for x in GATE_R[t]} for t in TABLES}
    out["R"] = all(got_r[t][x] is not None and abs(got_r[t][x] - GATE_R[t][x]) <= GATE_R_TOL for t in TABLES
                   for x in GATE_R[t])
    out["R_values"] = got_r
    out["T"] = {x: an["old"]["whole"]["M"].get(x, {}).get("seeds", 0) == len(SEEDS) for x in LAYER_SIDES}
    got_o = {t: {x: an["old"][t]["M"].get(x, {}).get("heldout", {}).get("point") for x in GATE_O[t]} for t in TABLES}
    out["O"] = all(got_o[t][x] is not None and abs(got_o[t][x] - GATE_O[t][x]) <= GATE_O_TOL for t in TABLES
                   for x in GATE_O[t])
    out["O_values"] = got_o
    return out


def fmt(s):
    return f"{s['point']:+.4f} [{s['lo']:+.4f}, {s['hi']:+.4f}]"


def rules(score_path, summary_path=None, json_path=None):
    sc = json.loads(Path(score_path).read_text())
    an = sc["anatomy"]
    g = gates(sc)
    v = {"gates": g}
    lines = ["Stage 260, parts L and W: where C's network drops the anatomy, and stage 251's words under a wider grid "
             "(rules in causal/stage260/NOTES.md)",
             f"subjects: {an['subjects']}; readable measures: whole {an['old']['whole']['readable']}, own "
             f"{an['old']['own']['readable']}; missing: {sc['missing'] or 'none'}", ""]
    for key, gate in sorted(g["E_detail"].items()):
        if gate:
            worst = (min(r["min_corr"] for r in gate["views"]), max(r["max_rms_over_sd"] for r in gate["views"]))
            lines.append(f"gate E {key}: {'passes' if gate['passes'] else 'FAILS'} (smallest correlation {worst[0]:.6f}, "
                         f"largest RMS / SD {worst[1]:.5f})")
    lines += [f"gate E: {'passes' if g['E'] else 'FAILS'}",
              f"gate R (recomputed codes, old reader, within {GATE_R_TOL}): {'passes' if g['R'] else 'FAILS'} "
              + json.dumps({t: {x: (None if y is None else round(y, 6)) for x, y in d.items()} for t, d in g["R_values"].items()}),
              "gate T (three seeds per layer): " + ", ".join(f"{x} {'passes' if ok else 'FAILS'}" for x, ok in g["T"].items()),
              f"gate O (stage 251's M by the job's old reader, within {GATE_O_TOL}): {'passes' if g['O'] else 'FAILS'} "
              + json.dumps({t: {x: (None if y is None else round(y, 6)) for x, y in d.items()} for t, d in g["O_values"].items()}),
              ""]
    if g["E"] and g["R"] and all(g["T"].values()):
        w = words(an, "old", PIECES_L)
        r = reading_l(w)
        lines.append("PART L (held out, old reader; carries: Δ ≥ .03, interval above 0, seeds separated; none: |Δ| ≤ .01, "
                     "interval within ±.03):")
        for p, (x, y) in PIECES_L.items():
            for t in TABLES:
                d = an["old"][t]["diffs"][p]["heldout"]
                lines.append(f"   {NAMES[p]} = M({x}) − M({y}), {t}: {fmt(d)} → {w[p][t].upper()}; seeds "
                             + " ".join(f"{m:.4f}" for m in seeds_of(an['old'][t], x)) + " | "
                             + " ".join(f"{m:.4f}" for m in seeds_of(an['old'][t], y)))
        lines += ["", f"READING (part L): {r['word'].upper()}"] + [f"   {x}" for x in r["lines"]] + [""]
        v["part_l"] = {"words": w, "reading": r}
    else:
        lines += ["PART L NOT READ: a gate fails", ""]
        v["part_l"] = {"reading": "not read (a gate fails)"}
    if g["O"]:
        old_w, wide_w = words(an, "old", PIECES_W), words(an, "wide", PIECES_W)
        rw = rule_w(old_w, wide_w)
        lines.append("PART W (stage 251's pieces, held out):")
        for p, (x, y) in PIECES_W.items():
            for t in TABLES:
                lines.append(f"   {P251.DEFINITIONS[p]}, {t}: old {fmt(an['old'][t]['diffs'][p]['heldout'])} → "
                             f"{old_w[p][t]}; wide {fmt(an['wide'][t]['diffs'][p]['heldout'])} → {wide_w[p][t]}")
        lines += [f"RULE W: {rw['word'].upper()}" + (f" ({'; '.join(rw['changed'])})" if rw["changed"] else ""), ""]
        v["part_w"] = {"old": old_w, "wide": wide_w, "rule": rw}
        if old_w != {p: {t: WORDS_251[p] for t in TABLES} for p in PIECES_W}:
            lines.append("note: the old reader's words here differ from stage 251's (gate O passed): described")
    else:
        lines += ["PART W NOT READ: gate O fails", ""]
        v["part_w"] = {"rule": "not read (gate O fails)"}
    lines.append("described:")
    for t in TABLES:
        for reader in READERS:
            ms = an[reader][t]["M"]
            lines.append(f"   M held out, {t}, {reader} reader: "
                         + ", ".join(f"{x} {ms[x]['heldout']['point']:.4f}" for x in SIDES if x in ms))
    for t in TABLES:
        for name in (*REST_L, *DESCRIBED):
            d = an["old"][t]["diffs"].get(name)
            if d:
                lines.append(f"   {name}, {t}, old reader: held out {fmt(d['heldout'])}; all {fmt(d['all'])}")
        wl = words(an, "wide", PIECES_L)
        lines.append(f"   part L under the wide reader, {t}: " + "; ".join(
            f"{NAMES[p]} {fmt(an['wide'][t]['diffs'][p]['heldout'])} ({wl[p][t]})" for p in PIECES_L
            if p in an["wide"][t]["diffs"]))
    for reader in READERS:
        for t in TABLES:
            s = an["settings"][reader][t]["all"]
            if s:
                lines.append(f"   {reader} reader, {t}: fits at the grid's ends: gamma low {s['gamma_low']:.2f} high "
                             f"{s['gamma_high']:.2f}; alpha low {s['alpha_low']:.2f} high {s['alpha_high']:.2f}; ridge "
                             f"stage low {s['first_low']:.2f} high {s['first_high']:.2f} ({s['fits']} fits)")
    for key, info in sorted(sc.get("layers", {}).items()):
        lines.append(f"   variance kept by 100 components, {key}: "
                     + ", ".join(f"{layer} {k[0]:.3f}/{k[1]:.3f}" for layer, k in info["kept"].items()))
    text = "\n".join(lines)
    print(text)
    if summary_path:
        Path(summary_path).write_text(text + "\n")
    if json_path:
        Path(json_path).write_text(json.dumps(v, indent=1, default=str))
    return v


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("score")
    s.add_argument("out")
    for flag in ("--adni", "--bank2", "--anchors", "--freesurfer", "--manifest"):
        s.add_argument(flag, required=True)
    r = sub.add_parser("rules")
    r.add_argument("score")
    r.add_argument("--summary")
    r.add_argument("--json")
    a = p.parse_args()
    if a.cmd == "score":
        score(a.out, a)
    else:
        rules(a.score, a.summary, a.json)


if __name__ == "__main__":
    main()
