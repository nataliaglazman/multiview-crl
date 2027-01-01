"""Stage 305's scorer (rules: causal/stage305/NOTES.md, written 22 Dec before any run or code).

    python score305.py join ADNI                                     # cluster: each seed's 16 parcel codes side by side
    python score305.py score OUT.json ADNI --anchors CSV --freesurfer CSV --manifest CSV             # cluster, CPU
    python score305.py rules SCORE.json [--summary TXT]              # PC

join writes per-person codes and stays on the cluster (ADNI/stage305/joined). Everything in OUT.json is an aggregate.
Reused unchanged: stage 281's reads (core281, on stage 260's reader), stage 288's memorisation and agreement, stage 187's
FreeSurfer table. New here: the joined codes, and one kernel per block of 32 units among the reader's choices.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np

SEEDS = (42, 1, 2)
PARCELS = tuple(f"g{i:02d}" for i in range(16))
UNITS, LAST = 32, 20000
STEPS = tuple(range(0, LAST + 1, 2000))
SPLITS = ("train", "val", "test")
RUN = "adni_n4_96_geo16_{p}_codebatch_predict0_c32_20k_j3_aeenc_scanonly_s{s}"
R_STOP = "stage272/exports_ckpt/adni_n4_96_codebatch_predict0_c512_20k_j3_aeenc_scanonly_s{s}_step{k}k.npz"
R_STOPS = {42: 8000, 1: 16000, 2: 8000}  # stage 272
AE512 = "stage175/ae96_u512_s{s}/trained.npz"
BOX, BOX_K = "stage256/exports/s{s}.npz", 512  # its top 512 components

# sides: letter + units (stage 288's helpers read the width from the name)
ER, ER_LAST, FLOOR, RS, AE, RS3, BOXES = "R512", "R512at20", "U512", "C512", "A512", "C1536", "B512"
NAMES = {ER: "regional code (E's network in 16 parcels)", RS: "R_stop (E's network on the whole brain)",
         AE: "ae512 (autoencoder, whole brain)", RS3: "three R_stop seeds joined, 1,536 units",
         ER_LAST: "regional code at step 20,000", FLOOR: "regional code, untrained", BOXES: "stage 256's box code, 512 components"}
SIDES = tuple(NAMES)
DIFFS = ((ER, RS), (ER, AE), (ER, RS3), (ER, BOXES), (ER, ER_LAST), (ER, FLOOR))
TABLES, OWN_K = ("whole", "own"), 5
GATE_OLD = {RS: {"whole": 0.280704, "own": 0.232381}, AE: {"whole": 0.240432, "own": 0.184586}}  # stages 272, 251
GATE_WIDE = {RS: {"whole": 0.284572, "own": 0.233428}, AE: {"whole": 0.246758, "own": 0.189463}}  # stage 281's M_wide
GATE_DROPS, GATE_AGREE = {42: 0.179809, 1: 0.234971, 2: 0.113000}, 0.968716  # stage 272: R_stop's
TOL, MIN_SEEDS = 0.002, 2
GAIN, LEVEL = 0.03, 0.01  # stage 187's margins
GROUPS = {  # stage 156's measures of the three groups
    "medial temporal": ("ST29SV", "ST88SV", "ST12SV", "ST71SV", "ST24CV", "ST24TA", "ST83CV", "ST83TA", "ST44CV", "ST44TA",
                        "ST103CV", "ST103TA"),
    "deep grey": ("ST61SV", "ST120SV", "ST16SV", "ST75SV", "ST53SV", "ST112SV", "ST42SV", "ST101SV"),
    "ventricles": ("ST37SV", "ST96SV", "ST30SV", "ST89SV", "ST127SV", "ST9SV")}


# --- the codes (cluster) ---------------------------------------------------------------------------------------------


def export_of(path):
    with np.load(path) as d:
        meta = json.loads(str(d["meta"])) if "meta" in d.files else {}
        return {s: d[f"code_{s}"].astype(np.float32) for s in SPLITS}, {s: d[f"ids_{s}"].astype(str) for s in SPLITS}, meta


def side_by_side(parts, ids):
    """Codes joined along the units, after checking that each holds `ids`, the reference's people in its order."""
    for name, _, theirs in parts:
        if any(not np.array_equal(theirs[s], ids[s]) for s in SPLITS):
            raise SystemExit(f"{name}: its people are not R_stop's in R_stop's order")
    out = {s: np.concatenate([code[s] for _, code, _ in parts], axis=2) for s in SPLITS}
    if any(not np.isfinite(v).all() for v in out.values()):
        raise SystemExit("a code is not finite")
    return out


def save(folder, label, codes, ids, meta):
    path = Path(folder) / f"{label}.npz"
    np.savez(path, **{f"code_{s}": codes[s] for s in SPLITS}, **{f"ids_{s}": ids[s] for s in SPLITS}, meta=json.dumps(meta))
    return path


def parcel_codes(adni, seed):
    """One seed's stopping points and what is missing (gate T): every parcel's curve holds all evaluations and names a
    stop, and its exports at the stop, step 20,000 and untrained exist."""
    root, stops, missing = Path(adni) / "stage305", {}, []
    for p in PARCELS:
        curve = root / "curves" / f"{p}_s{seed}.json"
        if not curve.exists():
            missing.append(f"{p}: no curve")
            continue
        c = json.loads(curve.read_text())
        rows = c["curve"]
        best = min((r["heldout_loss"], r["step"]) for r in rows if r["step"] > 0)[1]
        if tuple(r["step"] for r in rows) != STEPS or best != c["stop"] or (c["parcel"], c["seed"]) != (p, seed):
            missing.append(f"{p}: its curve is not whole or names another stop")
            continue
        stops[p] = best
        for step in (best, LAST, 0):
            if not (root / "exports" / f"{RUN.format(p=p, s=seed)}_step{step:05d}.npz").exists():
                missing.append(f"{p}: no export at step {step}")
    return stops, missing


def joined(adni, seed, steps, ids):
    parts = []
    for p in PARCELS:
        name = f"{RUN.format(p=p, s=seed)}_step{steps[p]:05d}"
        code, theirs, meta = export_of(Path(adni) / "stage305" / "exports" / f"{name}.npz")
        if meta["step"] != steps[p] or f"_geo16_{p}_" not in meta["run"] or code["train"].shape[2] != UNITS:
            raise SystemExit(f"{name}: records step {meta['step']}, run {meta['run']}, {code['train'].shape[2]} units")
        parts.append((name, code, theirs))
    return side_by_side(parts, ids)


def components(code, k):
    """Each view's top k principal components, units standardized and components fitted on the training people."""
    out = {s: [] for s in SPLITS}
    for v in range(2):
        mean, sd = code["train"][v].mean(0, dtype=np.float64), code["train"][v].std(0, dtype=np.float64)
        sd = np.where(sd > 1e-8, sd, 1.0)
        _, _, vt = np.linalg.svd((code["train"][v] - mean) / sd, full_matrices=False)
        for s in SPLITS:
            out[s].append(((code[s][v] - mean) / sd) @ vt[:k].T)
    return {s: np.stack(x).astype(np.float32) for s, x in out.items()}


def join(adni):
    adni = Path(adni)
    folder = adni / "stage305" / "joined"
    folder.mkdir(parents=True, exist_ok=True)
    rstop = {s: export_of(adni / R_STOP.format(s=s, k=R_STOPS[s] // 1000)) for s in SEEDS}
    ids = rstop[SEEDS[0]][1]
    report = {"stops": {}, "missing": {}}
    for s in SEEDS:
        stops, missing = parcel_codes(adni, s)
        report["stops"][s], report["missing"][s] = stops, missing
        if missing:
            continue
        for side, steps in ((ER, stops), (ER_LAST, dict.fromkeys(PARCELS, LAST)), (FLOOR, dict.fromkeys(PARCELS, 0))):
            save(folder, f"{side}_s{s}", joined(adni, s, steps, ids), ids, {"side": side, "steps": steps})
    save(folder, f"{RS3}_s0", side_by_side([(f"R_stop s{s}", *rstop[s][:2]) for s in SEEDS], ids), ids, {"side": RS3})
    for s in SEEDS:
        with np.load(adni / BOX.format(s=s)) as d:
            code = {x: np.stack([d[f"{x}_{v}"].reshape(len(d[f"{x}_{v}"]), -1) for v in ("t1", "flair")]) for x in SPLITS}
            theirs = {x: d[f"{x}_ids"].astype(str) for x in SPLITS}
        side_by_side([(f"stage 256 s{s}", code, theirs)], ids)
        save(folder, f"{BOXES}_s{s}", components(code, BOX_K), ids, {"side": BOXES})
    (adni / "stage305" / "joined.json").write_text(json.dumps(report, indent=1))
    for s in SEEDS:
        print(f"seed {s}: {len(report['stops'][s])} of 16 parcels; missing {report['missing'][s] or 'nothing'}", flush=True)
    print("JOINED", len(ids["train"]), "training people", flush=True)


def paths(adni):
    adni = Path(adni)
    folder, out = adni / "stage305" / "joined", {}
    for side in SIDES:
        for s in (0,) if side == RS3 else SEEDS:
            own = {RS: adni / R_STOP.format(s=s, k=R_STOPS.get(s, 0) // 1000), AE: adni / AE512.format(s=s)}
            path = own.get(side, folder / f"{side}_s{s}.npz")
            if path.exists():
                out[f"{side}_s{s}"] = str(path)
    return out


# --- the reader: stage 281's wide reader, with a kernel per block among its choices ----------------------------------


BLOCK_SHARE = {}  # label -> [fits that took a block kernel, fits]


def block_kernel(x_train, x_held, gammas, alphas, width=UNITS):
    """panel_check.LooKernel, plus per gamma the mean of one RBF kernel per block of `width` units."""
    import panel_check

    kern = panel_check.LooKernel(x_train, x_held, gammas=gammas, alphas=alphas)
    a, b = kern.design_train[:, 1:], kern.design_test[:, 1:]
    if a.shape[1] <= width:
        return kern
    if a.shape[1] % width:
        raise ValueError(f"{a.shape[1]} units are not blocks of {width}")

    def distances(p, q):
        return [np.maximum((p[:, c] ** 2).sum(1)[:, None] + (q[:, c] ** 2).sum(1)[None] - 2 * p[:, c] @ q[:, c].T, 0)
                for c in (slice(i, i + width) for i in range(0, a.shape[1], width))]

    fit, held = distances(a, a), distances(b, a)
    for g in gammas:
        lam, vec = np.linalg.eigh(np.mean([np.exp(-g / width * d) for d in fit], axis=0))
        kern.kernels[("blocks", g)] = (np.maximum(lam, 0.0), vec, np.mean([np.exp(-g / width * d) for d in held], axis=0))
    return kern


def predict_blocks(width=UNITS):
    import score260

    grid = score260.GRIDS["wide"]

    def predict(x_train, x_held, y_train):
        from sklearn.linear_model import RidgeCV

        kern = block_kernel(x_train, x_held, grid["gammas"], grid["alphas"], width)
        mean, sd = x_train.mean(0), x_train.std(0) + 1e-12
        ridge = RidgeCV(alphas=grid["ridge"], alpha_per_target=True).fit((x_train - mean) / sd, y_train)
        linear = np.asarray(ridge.predict((x_held - mean) / sd)).reshape(len(x_held), y_train.shape[1])
        kernel, best, _ = score260.kprime_columns(kern, y_train, grid["ridge"])
        share = BLOCK_SHARE.setdefault(score260.CURRENT["label"], [0, 0])
        share[0] += int((best >= len(grid["gammas"]) * len(grid["alphas"])).sum())
        share[1] += len(best)
        return {"linear": linear, "kernel": kernel}

    return predict


# --- the reads (cluster) ---------------------------------------------------------------------------------------------


def interval(point, samples):
    lo, hi = np.percentile(samples, [2.5, 97.5])
    return {"point": float(point), "lo": float(lo), "hi": float(hi)}


def summarise(res, sides, columns, sets):
    """Held-out M per side and the paired differences, over each named set of measures (indices into `columns`)."""
    import core281 as C

    per = {}
    for side in sides:
        labs = [f"{side}_s{s}" for s in (0, *SEEDS) if f"{side}_s{s}" in res["r2h"]]
        if labs:
            median, each, _ = C.code_stats(res, labs)
            per[side] = (median[columns], each[:, columns], C.code_boot(res, labs)[:, columns], labs)
    out = {}
    for name, keep in sets.items():
        if not len(keep):
            continue
        out[name] = {
            "measures": int(len(keep)),
            "M": {x: {**interval(m[keep].mean(), b[:, keep].mean(1)),
                      "seeds": {lab: float(e[keep].mean()) for lab, e in zip(labs, each)}} for x, (m, each, b, labs) in per.items()},
            "diffs": {f"{x}-{y}": interval((per[x][0] - per[y][0])[keep].mean(), (per[x][2] - per[y][2])[:, keep].mean(1))
                      for x, y in DIFFS if x in per and y in per}}
    return out, {x: per[x][0].tolist() for x in per}


def anatomy(codes, a):
    import adni_anchors as A
    import core281 as C
    import own_parts as O
    import score260
    import shared_measures as SM
    import width as W

    reps, ids = A.representations(codes, {}, [], a.bank)
    values, near, _ = A.load_anchors(a.anchors, manifest=a.manifest)
    raw, cols, _ = SM.raw_measures(a.anchors, a.freesurfer)
    names, rows_tr, rows_he, x_tr, x_he, _, _ = O.table(raw, cols, ids[0], ids[1], {s for s in values if s in near})
    n_train, m = len(ids[0]), len(names)
    rows = np.concatenate([rows_tr, n_train + rows_he])
    y = np.hstack([np.vstack(O.own(x_tr, x_he, k)[:2]) for k in (0, OWN_K)])  # both tables, read in one pass
    columns = {t: np.arange(i * m, (i + 1) * m) for i, t in enumerate(TABLES)}
    present = [side for side in SIDES if any(k.rsplit("_s", 1)[0] == side for k in reps)]
    labels = [k for k in reps if k != "image"]
    refs = [k for k in labels if k.rsplit("_s", 1)[0] in (RS, AE)]
    out = {"people": {"train": len(rows_tr), "heldout": len(rows_he)}, "measures": m, "names": names, "tables": {}}
    reads = {}
    for reader, predict, wanted in (("old", C.predict_k("old"), [*refs, "image"]), ("wide", C.predict_k("wide"), labels),
                                    ("blocks", predict_blocks(), labels)):
        t = time.time()
        score260.RECORD.clear()  # its counts are sized by the reader's grid
        reads[reader] = C.read_group(reps, rows, n_train, y, predict, labels=wanted, boot_seed=C.BOOT_SEED_FS)
        print(f"anatomy, reader {reader}: {len(wanted)} codes, {time.time() - t:.0f} s", flush=True)
    image = reads["old"]["r2"]["image"]
    for t in TABLES:
        c = columns[t]
        readable = np.flatnonzero(np.maximum(image["T1"]["kernel"][c], image["FLAIR"]["kernel"][c]) >= W.READABLE)
        sets = {"all": readable, **{g: np.array([j for j in readable if names[j] in codes_], dtype=int) for g, codes_ in GROUPS.items()}}
        out["tables"][t] = {"readable": len(readable)}
        for reader, res in reads.items():
            block, each = summarise(res, present, c, sets)
            out["tables"][t][reader] = block
            if reader == "blocks":
                out["tables"][t]["per_measure"] = {x: each[x] for x in (ER, RS, AE) if x in each}
        print(f"anatomy {t}: {len(readable)} readable; held-out M "
              + ", ".join(f"{x} {v['point']:.3f}" for x, v in out["tables"][t]["blocks"]["all"]["M"].items()), flush=True)
    out["block_share"] = {k: v[0] / v[1] for k, v in BLOCK_SHARE.items()}
    return out


def score(path, a):
    import score288 as P
    import seeds260

    codes = paths(a.adni)
    report = {"join": json.loads((Path(a.adni) / "stage305" / "joined.json").read_text()), "loaded": sorted(codes),
              "curves": {}}
    for s in SEEDS:
        for p in PARCELS:
            f = Path(a.adni) / "stage305" / "curves" / f"{p}_s{s}.json"
            if f.exists():
                report["curves"][f"{p}_s{s}"] = json.loads(f.read_text())

    def write():
        Path(path).write_text(json.dumps(report, indent=1))

    report["anatomy"] = anatomy(codes, a)
    write()
    pair = {k: v for k, v in codes.items() if k.rsplit("_s", 1)[0] in (ER, RS)}
    arrays, _, (n_train, n_new) = seeds260.load(pair)
    report["people"] = {"train": n_train, "new": n_new}
    P.MEMORISED = P.AGREEING = (RS, ER)
    P.CELLS = ((ER, RS),)
    report["memorisation"] = {side: {str(s): r for s, r in rows.items()} for side, rows in P.memorised(arrays, n_train).items()}
    write()
    report["agreement"], _ = P.agreement(arrays, n_train)
    write()
    print("SCORE", path, flush=True)


# --- the rule (PC) ---------------------------------------------------------------------------------------------------


def word(d):
    if d["point"] >= GAIN and d["lo"] > 0:
        return "gains"
    if d["point"] <= -GAIN and d["hi"] < 0:
        return "costs"
    if abs(d["point"]) <= LEVEL and -GAIN < d["lo"] and d["hi"] < GAIN:
        return "level"
    return "unresolved"


def reading(words):
    words = set(words)
    if "gains" in words:
        return "mixed" if "costs" in words else "the regional code reads more"
    if "costs" in words:
        return "the regional code reads less"
    return "the regional code reads as much" if words == {"level"} else "no clear difference"


def gates(sc):
    """(problems of gate R, seeds that pass gate T)."""
    problems = []
    for reader, want in (("old", GATE_OLD), ("wide", GATE_WIDE)):
        for side, tables in want.items():
            for t, m in tables.items():
                have = sc["anatomy"]["tables"][t][reader]["all"]["M"].get(side, {}).get("point", float("nan"))
                if not abs(have - m) <= TOL:
                    problems.append(f"{NAMES[side]}, {t}, {reader} reader: {have:.6f}, wanted {m:.6f}")
    seeds = [s for s in SEEDS if not sc["join"]["missing"][str(s)] and f"{ER}_s{s}" in sc["loaded"]]
    return problems, seeds


def check_272(sc):
    """The described measures' own reference: R_stop's drops and agreement as stage 272 found them."""
    try:
        gaps = [abs(sc["memorisation"][RS][str(s)]["own"]["drop"] - d) for s, d in GATE_DROPS.items()]
        gaps.append(abs(sc["agreement"]["sides"][RS]["kernel"]["a"]["median"] - GATE_AGREE))
    except KeyError as missing:
        return f"not read ({missing} is missing)"
    return "passes" if max(gaps) <= TOL else f"FAILS (largest gap {max(gaps):.4f}): do not read memorisation or agreement"


def fmt(d):
    return f"{d['point']:+.3f} [{d['lo']:+.3f}, {d['hi']:+.3f}]"


def rules(path, summary=None):
    sc = json.loads(Path(path).read_text())
    problems, seeds = gates(sc)
    lines = ["== Stage 305: E's network in every parcel, on ADNI", f"gate R: {'passes' if not problems else 'FAILS: ' + '; '.join(problems)}",
             f"gate T: seeds {seeds}" + "".join(f"; s{s} lacks {', '.join(m)}" for s, m in sc["join"]["missing"].items() if m)]
    verdict = None
    if problems or len(seeds) < MIN_SEEDS:
        lines.append("NOT READ: a gate fails")
    else:
        tables = sc["anatomy"]["tables"]
        d = {t: tables[t]["blocks"]["all"]["diffs"][f"{ER}-{RS}"] for t in TABLES}
        words = {t: word(d[t]) for t in TABLES}
        verdict = reading(words.values()) + ("" if len(seeds) == 3 else " (two seeds)")
        lines += [f"VERDICT: {verdict}", *(f"  {t}: {fmt(d[t])}: {words[t]}" for t in TABLES)]
        for t in TABLES:
            for g, block in tables[t]["blocks"].items():
                plain = tables[t]["wide"][g]["M"]
                lines.append(f"-- {t} table, {'all readable measures' if g == 'all' else g} ({block['measures']}): held-out M (without block kernels)")
                lines += [f"   {m['point']:.3f} ({plain[x]['point']:.3f})  {NAMES[x]}; seeds {', '.join(f'{v:.3f}' for v in m['seeds'].values())}"
                          for x, m in block["M"].items()]
                lines += [f"   {fmt(v)}  regional minus {NAMES[k.split('-')[1]]}" for k, v in block["diffs"].items()]
        for side, rows in sc.get("memorisation", {}).items():
            lines.append(f"-- memorisation, {NAMES[side]}: own-part drop {', '.join('s%s %.3f' % (s, r['own']['drop']) for s, r in rows.items())}")
        if "agreement" in sc:
            lines.append("-- agreement across seeds (top 20 components): " + ", ".join(
                f"{NAMES[x]} {v['kernel']['a']['median']:.3f}" for x, v in sc["agreement"]["sides"].items()))
        lines.append("-- check of these two against stage 272 (R_stop's drops and agreement, within .002): " + check_272(sc))
        lines.append("-- participation ratio (T1, FLAIR): " + "; ".join(
            f"{k} {v[0]:.0f}, {v[1]:.0f}" for k, v in sc.get("agreement", {}).get("participation", {}).items()))
        lines.append("-- share of fits that chose a block kernel: " + ", ".join(f"{k} {v:.2f}" for k, v in sc["anatomy"]["block_share"].items()))
        lines.append("-- parcels: stopping point (thousands of steps) and held-out loss there, seeds 42, 1, 2")
        for p in PARCELS:
            rows = [sc["curves"].get(f"{p}_s{s}") for s in SEEDS]
            lines.append(f"   {p}: " + "; ".join("-" if r is None else "{:.0f}, {:.3f}".format(
                r["stop"] / 1000, next(x["heldout_loss"] for x in r["curve"] if x["step"] == r["stop"])) for r in rows))
        slow = [k for k, r in sc["curves"].items() if not r["training_loss"]["first"] or not r["training_loss"]["last"]
                or r["training_loss"]["last"] > r["training_loss"]["first"] / 2]
        lines.append(f"-- runs whose training loss did not halve: {', '.join(slow) or 'none'}")
    text = "\n".join(lines)
    print(text)
    if summary:
        Path(summary).write_text(text + "\n")
    return verdict


def main():
    p = argparse.ArgumentParser()
    p.add_argument("what", choices=("join", "score", "rules"))
    p.add_argument("paths", nargs="+")
    p.add_argument("--bank")
    p.add_argument("--anchors")
    p.add_argument("--freesurfer")
    p.add_argument("--manifest")
    p.add_argument("--summary")
    a = p.parse_args()
    if a.what == "join":
        join(a.paths[0])
    elif a.what == "score":
        a.adni = a.paths[1]
        a.bank = a.bank or f"{a.adni}/bank_n4_96"
        score(a.paths[0], a)
    else:
        rules(a.paths[0], a.summary)


if __name__ == "__main__":
    main()
