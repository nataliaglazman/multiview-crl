"""Stage 155: stage 149's read map, unchanged, on stage 97's 7- and 8-unit charts of the M10 codes (rules in HANDOFF
section 6, written 7 Dec about 22:40, before this code ran).

  python chart_map.py parity [--jobs 4]   stage 149's ceiling records (a), (b), (c) and its M10 s66 record, to 1e-6
  python chart_map.py score [--jobs 6]    the 20 charts (rules H7, H8) and the curve ceiling (d); refuses unless
                                          parity passed
  python chart_map.py unique [--jobs 6]   the unique-share table (described)
  python chart_map.py rules               rules H7 and H8, then the described tables, into summary.txt
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
CAUSAL = HERE.parent
STAGE149 = CAUSAL / "stage149"
STAGE97 = CAUSAL / "stage97"
for p in (CAUSAL / "stage137", CAUSAL / "stage145", STAGE149, CAUSAL / "stage151"):
    sys.path.insert(0, str(p))

import parcel_map as P  # noqa: E402
import read_map as M  # noqa: E402

R, F, G = M.R, M.F, M.G
M10 = "ssl_uni_jitter_nopatch_restail_t104_causal_nofield_fixedpos_abl_codebatch_predict1_c10_20k_a100_s{}.npz"
SEEDS = tuple(range(66, 76))
WIDTHS = (7, 8)
FAMILY = {7: "CHART7", 8: "CHART8"}
RULE = {7: "H7", 8: "H8"}
LABEL = {"CEILING_D": "ceiling (d)"}
CARRIED = M.CARRIED  # of the ten charts at one width
FLOOR_MARK = 2  # of stage 149's three M10 floors
CURVES = ("brain^2", "brain x lr", "tanh(ventricle + thickness)")
OUT = {"parity": HERE / "parity.json", "charts": HERE / "charts.json", "unique": HERE / "unique.json"}
PARITY = HERE / "parity.txt"
TEST = HERE / "test.txt"
SUMMARY = HERE / "summary.txt"
CARRIES = {7: "the chart at |C| carries step A's pieces, found from the images without labels",
           8: "the chart at |C|+1 carries step A's pieces, found from the images without labels"}
READING = {
    "carries": "the spare directions are the likely cause of B2's misses, and the chart at |C| is where the method "
               "reads regional sub-blocks; ADNI would need its own rules",
    "does not": "the spare-direction reading is not enough: the charts' non-linearity or the map itself is the limit, "
                "and the region line waits until after 22 Jan (the user's call)",
    "unresolved": "none was fixed for an unresolved H7"}


def chart_path(width, seed):
    return STAGE97 / "bundles" / f"c{width}_s{seed}.npz"


def load_chart(path, width):
    """The chart's code per view, after checking its rows are the bank's test subjects in order."""
    bundle = np.load(path, allow_pickle=True)
    if not np.allclose(np.asarray(bundle["z_content"], np.float64), F.factors("test"), atol=1e-3):
        raise ValueError(f"{path}: its factors are not the bank's test subjects in order")
    emb = {v: bundle[R.EMB[v]] for v in F.VIEWS}
    if any(e.shape != (len(bundle["z_content"]), width) for e in emb.values()):
        raise ValueError(f"{path}: not a {width}-unit chart")
    return emb


def curve_code():
    """Ceiling (d): the seven factors and brain^2, brain x lr, tanh(ventricle + thickness), each standardized, rotated
    by stage 149's matrix (seed 149; its three noise columns are drawn first, as in read_map.ceiling_codes)."""
    z = F.factors("test")
    rng = np.random.default_rng(M.SEED)
    rng.standard_normal((len(z), 3))
    q = np.linalg.qr(rng.standard_normal((10, 10)))[0]
    s = G.standardized(z)
    f = {n: s[:, G.NAMES.index(n)] for n in G.NAMES}
    curves = G.standardized(np.column_stack([f["brain"] ** 2, f["brain"] * f["lr"],
                                             np.tanh(f["ventricle"] + f["thickness"])]))
    return np.column_stack([s, curves]) @ q, q


def run(out, jobs, tasks, fn):
    from joblib import Parallel, delayed

    records = Parallel(n_jobs=jobs, backend="loky")(delayed(fn)(*t) for t in tasks)
    Path(out).write_text(json.dumps({"stage": 155, "codes": records}, indent=1) + "\n")
    return records


# ---- parity: this stage's calls must give stage 149's records ----

def parity_job(key):
    if key == "M10 s66":
        return M.score_bundle(CAUSAL / M10.format(66))
    return M.ceiling_job(key, M.ceiling_codes()[key])


def named(record):
    """The fields the rules name for M10 s66: per view, each crop's rank and each piece's dims, coverage, purity and
    recovered; and recovered in both views."""
    return {"recovered": record["recovered"],
            "views": {v: {"ranks": {c: record["views"][v]["crops"][c]["rank"] for c in F.CROPS},
                          "pieces": [{k: p[k] for k in ("dims", "coverage", "purity", "recovered")}
                                     for p in record["views"][v]["pieces"]]} for v in F.VIEWS}}


def whole(record):
    return {k: record[k] for k in ("recovered", "views")}


def mismatches(bad):
    return "matches" if not bad else f"{len(bad)} mismatches, first {bad[:3]}"


def parity(jobs):
    keys = ("a", "b", "c", "M10 s66")
    records = run(OUT["parity"], jobs, [(k,) for k in keys], parity_job)
    ceiling = {c["family"]: c for c in json.loads((STAGE149 / "ceiling.json").read_text())["codes"]}
    codes = {c["bundle"]: c for c in json.loads((STAGE149 / "read_map_codes.json").read_text())["codes"]}
    gate, described = [], []
    for key, rec in zip(keys, records):
        if key == "M10 s66":
            ref = codes[M10.format(66)]
            gate.append("M10 s66, stage 149's record (ranks, dims, coverage, purity, recovered; both views): "
                        + mismatches(P.compare(named(rec), named(ref), "M10 s66")))
            described.append("described: M10 s66, every field of stage 149's record: "
                             + mismatches(P.compare(whole(rec), whole(ref), "M10 s66")))
        else:
            ref = ceiling[f"CEILING_{key.upper()}"]
            gate.append(f"ceiling ({key}), stage 149's record: "
                        + mismatches(P.compare(whole(rec), whole(ref), f"ceiling ({key})")))
    kept, passed = M.gate({"codes": records[:2]})
    step_a = json.loads(R.STEP_A.read_text())
    names = [" + ".join(p["factors"]) for p in step_a["pieces"]]
    gate.append(f"stage 149's gate on the rerun ceilings: {'passes' if passed else 'fails'}; pieces kept: "
                + (", ".join(n for n, k in zip(names, kept) if k) or "none")
                + ("" if kept == M.gate(json.loads((STAGE149 / "ceiling.json").read_text()))[0]
                   else " (NOT stage 149's)"))
    ok = all(line.endswith("matches") for line in gate[:-1]) and passed and "NOT" not in gate[-1]
    lines = gate + described + [f"parity: {'passes' if ok else 'FAILS: nothing is scored until it passes (stage 155 rules)'}"]
    text = "\n".join(lines)
    print(text)
    PARITY.write_text(text + "\n")
    return ok


def parity_passed(path=PARITY):
    return path.exists() and path.read_text().strip().splitlines()[-1] == "parity: passes"


# ---- the charts and the curve ceiling ----

def score_job(kind, width=None, seed=None):
    if kind == "curve":
        code = curve_code()[0]
        return M.score_code("ceiling (d)", "CEILING_D", None, {v: code for v in F.VIEWS})
    path = chart_path(width, seed)
    return M.score_code(path.name, FAMILY[width], seed, load_chart(path, width))


def score(jobs):
    if not parity_passed():
        sys.exit("the parity check has not passed: nothing is scored (stage 155 rules)")
    if not M.gate(json.loads((STAGE149 / "ceiling.json").read_text()))[1]:
        sys.exit("stage 149's ceiling failed: no code is read (stage 149's rules)")
    tasks = [("curve",)] + [("chart", w, s) for w in sorted(WIDTHS, reverse=True) for s in SEEDS]  # widest first
    run(OUT["charts"], jobs, tasks, score_job)


# ---- unique shares (described) ----

def unique_share(zw, j, seed=0):
    """1 - held-out R2 of whitened direction j from the code's other directions (kernel ridge, crop_gate's GRID,
    inner 3-fold CV, cross-fitted over 5 folds)."""
    from sklearn.kernel_ridge import KernelRidge
    from sklearn.model_selection import GridSearchCV, KFold, cross_val_predict

    t = G.standardized(zw[:, j:j + 1])[:, 0]
    given = G.standardized(np.delete(zw, j, axis=1))
    folds = KFold(5, shuffle=True, random_state=seed)
    pred = cross_val_predict(GridSearchCV(KernelRidge(kernel="rbf"), G.GRID, cv=3), given, t, cv=folds)
    return float(np.mean((t - pred) ** 2))


def unique_codes():
    """(name, family, seed, view) -> code: the ceilings once (both views are the same code), M10 and both chart
    widths per view."""
    z = F.factors("test")
    out = {}
    ceiling = M.ceiling_codes()
    for k in ("a", "b", "c"):
        out[(f"ceiling ({k})", f"CEILING_{k.upper()}", None, "both")] = ceiling[k]
    out[("ceiling (d)", "CEILING_D", None, "both")] = curve_code()[0]
    for seed in SEEDS:
        bundle = np.load(CAUSAL / M10.format(seed), allow_pickle=True)
        if not np.allclose(np.asarray(bundle["z_content"], np.float64), z, atol=1e-3):
            raise ValueError(f"M10 s{seed}: its factors are not the bank's test subjects in order")
        for v in F.VIEWS:
            out[(f"M10 s{seed}", "M10", seed, v)] = bundle[R.EMB[v]]
        for w in WIDTHS:
            for v, code in load_chart(chart_path(w, seed), w).items():
                out[(f"chart {w} s{seed}", FAMILY[w], seed, v)] = code
    return out


def unique(jobs):
    from joblib import Parallel, delayed

    whitened = {key: R.whiten(code, R.REVISIONS[1]) for key, code in unique_codes().items()}
    tasks = [(key, j) for key, zw in whitened.items() for j in range(zw.shape[1])]
    shares = Parallel(n_jobs=jobs, backend="loky")(delayed(unique_share)(whitened[key], j) for key, j in tasks)
    by = {}
    for (key, _), s in zip(tasks, shares):
        by.setdefault(key, []).append(s)
    records = [{"name": k[0], "family": k[1], "seed": k[2], "view": k[3], "shares": v} for k, v in by.items()]
    OUT["unique"].write_text(json.dumps({"stage": 155, "codes": records}, indent=1) + "\n")


# ---- the rules and the described tables ----

def counts(records, n):
    return [sum(r["recovered"][i] for r in records) for i in range(n)]


def verdict(carried, n):
    if n and carried == n:
        return "carries"
    if carried <= n / 2:
        return "does not"
    return "unresolved"


def rule(counts_, kept, floor, need=CARRIED):
    """(pieces carried, pieces counted, verdict, marked pieces): a counted piece is carried if it is recovered in at
    least `need` codes; a carried piece that the untrained floor recovers in FLOOR_MARK or more of its codes is
    marked."""
    carried = [bool(keep) and k >= need for k, keep in zip(counts_, kept)]
    marks = [i for i, c in enumerate(carried) if c and floor[i] >= FLOOR_MARK]
    return sum(carried), sum(bool(k) for k in kept), verdict(sum(carried), sum(bool(k) for k in kept)), marks


def median(values):
    x = [float(v) for v in values if v is not None and np.isfinite(v)]
    return float(np.median(x)) if x else float("nan")


def load(path):
    path = Path(path)
    return json.loads(path.read_text())["codes"] if path.exists() else []


def by_family(records):
    out = {}
    for r in records:
        out.setdefault(r["family"], []).append(r)
    return out


def status(path, passed, label):
    path = Path(path)
    if not path.exists():
        return f"-- {label}: not run yet"
    text = path.read_text().strip().splitlines()
    return f"-- {label}: " + (text[-1] if text else "empty") + ("" if passed(path) else "  (NOT PASSED)")


def summary_lines(charts=OUT["charts"], uniq=OUT["unique"], parity_txt=PARITY, test_txt=TEST):
    step_a = json.loads(R.STEP_A.read_text())
    names = [" + ".join(p["factors"]) for p in step_a["pieces"]]
    ceiling = json.loads((STAGE149 / "ceiling.json").read_text())
    kept, passed = M.gate(ceiling)
    old = by_family(load(STAGE149 / "read_map_codes.json") + load(STAGE149 / "read_map_c8.json"))
    new = by_family(load(charts))
    floor = counts(old["FLOOR"], len(names))
    lines = ["== Stage 155: stage 149's read map on stage 97's 7- and 8-unit charts of the M10 codes",
             status(test_txt, lambda p: p.read_text().strip().endswith("OK"), "toy test"),
             status(parity_txt, parity_passed, "parity with stage 149"),
             f"-- step A's pieces: {' | '.join(names)}",
             f"-- stage 149's gate: {'passes' if passed else 'fails'}; pieces counted: "
             + ", ".join(n for n, k in zip(names, kept) if k)]
    lines.append("-- pieces recovered (both views), per family (stage 149: M10, C8, FLOOR; this stage: the charts)")
    for fam in ("M10", "C8", "FLOOR", "CHART7", "CHART8", "CEILING_D"):
        group = old.get(fam) or new.get(fam)
        if group:
            lines.append(f"   {LABEL.get(fam, fam):11s} ({len(group):2d} codes): "
                         + ", ".join(f"{k} {x}" for k, x in zip(names, counts(group, len(names)))))
    h7 = None
    for w in WIDTHS:
        group = new.get(FAMILY[w], [])
        if len(group) != len(SEEDS):
            lines.append(f"rule {RULE[w]}: not read ({len(group)} of {len(SEEDS)} {w}-unit charts scored)")
            continue
        carried, n, key, marks = rule(counts(group, len(names)), kept, floor)
        text = CARRIES[w] if key == "carries" else ("it does not" if key == "does not" else "unresolved")
        mark = "" if not marks else (" [marked: " + ", ".join(names[i] for i in marks) + f", which the untrained "
                                     f"floor also recovers in {FLOOR_MARK} or more of {len(old['FLOOR'])}: no "
                                     f"evidence of training]")
        lines.append(f"rule {RULE[w]}: {carried} of {n} pieces the ceiling recovers carried (recovered in at least "
                     f"{CARRIED} of {len(group)} {w}-unit charts): {text}{mark}")
        if w == 7:
            h7 = key
    if h7:
        lines.append(f"reading (fixed in the rules): {READING[h7]}")
    if not new:
        return lines
    lines += per_seed(names, old, new)
    lines += ranks(names, step_a, ceiling, old, new)
    lines += per_piece(names, old, new)
    lines += region_table(names, ceiling, old, new)
    lines += curve_lines(names, new)
    lines += unique_lines(load(uniq))
    return lines


def mark(record, n):
    return " ".join("+" if record["recovered"][i] else "." for i in range(n))


def per_seed(names, old, new):
    parent = {r["seed"]: r for r in old["M10"]}
    charts = {(r["family"], r["seed"]): r for f in FAMILY.values() for r in new.get(f, [])}
    linear = {w: json.loads((STAGE97 / f"chart_u{w}.json").read_text()) for w in WIDTHS}
    holds = {(w, s): linear[w][f"s97_c10_f97_s{s}"]["chart"]["holds"] for w in WIDTHS for s in SEEDS}
    n = len(names)
    lines = ["-- per seed: pieces recovered in both views (+) by the parent (stage 149's M10) and its 7- and 8-unit "
             "charts; each chart's linear rule (stage 97)",
             f"   (columns: {' | '.join(names)})",
             "   seed  parent      7-unit      8-unit      linear rule 7 / 8"]
    for s in SEEDS:
        cells = [mark(parent[s], n)] + [mark(charts[(FAMILY[w], s)], n) if (FAMILY[w], s) in charts else
                                        " ".join("?" * n) for w in WIDTHS]
        lines.append(f"   s{s}   " + "   ".join(cells) + "   "
                     + " / ".join("holds" if holds[(w, s)] else "fails" for w in WIDTHS))
    b = names.index("burden")
    for w in WIDTHS:
        rows = [(holds[(w, s)], charts[(FAMILY[w], s)]["recovered"][b]) for s in SEEDS if (FAMILY[w], s) in charts]
        hold = [r for h, r in rows if h]
        fail = [r for h, r in rows if not h]
        lines.append(f"   described, {w}-unit charts: burden recovered in {sum(hold)} of {len(hold)} that pass the "
                     f"linear rule and in {sum(fail)} of {len(fail)} that fail it")
    return lines


def families(ceiling, old, new, ceilings):
    """Label -> records: stage 149's ceilings (one record each), its M10 and C8, then this stage's curve ceiling and
    charts."""
    groups = {c["bundle"]: [c] for c in ceiling["codes"] if c["family"] in ceilings}
    groups.update({k: old[k] for k in ("M10", "C8")})
    if "CEILING_D" in new:
        groups["ceiling (d)"] = new["CEILING_D"]
    groups.update({k: new[k] for k in ("CHART7", "CHART8") if k in new})
    return groups


def ranks(names, step_a, ceiling, old, new):
    per, pair = R.factor_count(step_a)
    groups = families(ceiling, old, new, ("CEILING_A", "CEILING_B", "CEILING_C"))
    lines = ["-- each crop's rank (median over codes and views) against the factors that show in it (step A), and "
             "the overlaps"]
    for fam, cs in groups.items():
        r = {k: np.median([x["views"][v]["crops"][k]["rank"] for x in cs for v in F.VIEWS]) for k in F.CROPS}
        ov = {k: np.median([x["views"][v]["overlaps"][k] for x in cs for v in F.VIEWS]) for k in pair}
        lines.append(f"   {fam:22s} " + "  ".join(f"{k} {r[k]:.0f} ({per[k]})" for k in F.CROPS) + " | "
                     + "  ".join(f"{k} {ov[k]:.0f} ({pair[k]})" for k in pair))
    ref = {c["family"]: c for c in ceiling["codes"]}["CEILING_A"]
    for fam in ("CHART7", "CHART8"):
        if fam not in new:
            continue
        hits = [sum(x["views"][v]["crops"][k]["rank"] == ref["views"][v]["crops"][k]["rank"] for k in F.CROPS)
                for x in new[fam] for v in F.VIEWS]
        lines.append(f"   described, {fam}: ranks equal ceiling (a)'s in at least 3 of 4 crops in "
                     f"{sum(h >= 3 for h in hits)} of {len(hits)} code-views (all 4: {sum(h == 4 for h in hits)})")
    return lines


def per_piece(names, old, new):
    lines = ["-- per piece, median over codes and views: dims, coverage, purity, whole"]
    for fam, cs in [(k, old[k]) for k in ("M10", "C8")] + [(k, new[k]) for k in ("CHART7", "CHART8", "CEILING_D")
                                                           if k in new]:
        lines.append(f"   {LABEL.get(fam, fam)}")
        for i, nm in enumerate(names):
            vals = [c["views"][v]["pieces"][i] for c in cs for v in F.VIEWS]
            lines.append(f"      {nm:26s} dims {median(x['dims'] for x in vals):.0f}  coverage "
                         f"{median(x['coverage'] for x in vals):.2f}  purity {median(x['purity'] for x in vals):.2f}"
                         f"  whole {median(x['whole'] for x in vals):.2f}")
    return lines


def region_table(names, ceiling, old, new):
    groups = families(ceiling, old, new, ("CEILING_A",))
    lines = ["-- the region-to-code table: held-out R2 at which each crop reads the piece's directions (median over "
             "codes and views; - where the piece has none)"]
    for fam, cs in groups.items():
        lines.append(f"   {fam}")
        for i, nm in enumerate(names):
            cells = []
            for k in F.CROPS:
                x = [y for y in (c["views"][v]["pieces"][i]["read"][k] for c in cs for v in F.VIEWS) if y is not None]
                cells.append(f"{k} {np.median(x):.2f}" if x else f"{k}  -  ")
            lines.append(f"      {nm:26s} " + "  ".join(cells))
    return lines


def curve_lines(names, new):
    if "CEILING_D" not in new:
        return []
    c = new["CEILING_D"][0]
    lines = [f"-- the curve ceiling (d): the seven factors and {', '.join(CURVES)}, each standardized, rotated by "
             "stage 149's matrix (described)",
             "   recovered: " + ", ".join(f"{n} {'yes' if r else 'no'}" for n, r in zip(names, c["recovered"]))]
    for v in F.VIEWS:
        view = c["views"][v]
        lines.append(f"      reading {R.OTHER[v]:5s} crops: ranks "
                     + " ".join(f"{k}{view['crops'][k]['rank']}" for k in F.CROPS)
                     + " | dims " + " ".join(str(p["dims"]) for p in view["pieces"])
                     + " | coverage " + " ".join("-" if p["coverage"] is None else f"{p['coverage']:.2f}"
                                                 for p in view["pieces"])
                     + " | purity " + " ".join("-" if p["purity"] is None else f"{p['purity']:.2f}"
                                               for p in view["pieces"]))
    return lines


def share_cell(shares):
    s = np.asarray(shares)
    return f"{np.median(s):.2f} ({s.min():.2f}) [{int((s < M.READ_LINE).sum())}]"


def unique_lines(records):
    if not records:
        return ["-- unique shares: not run yet"]
    lines = ["-- unique share of each whitened direction: 1 - held-out R2 from the code's other directions (kernel "
             "ridge, crop_gate's GRID, 5 folds); median (smallest) [number below .10]"]
    by = {(r["name"], r["view"]): r["shares"] for r in records}
    for k in ("a", "b", "c", "d"):
        s = by.get((f"ceiling ({k})", "both"))
        if s:
            lines.append(f"   ceiling ({k})  dims {len(s):2d}  {share_cell(s)}")
    cols = [("M10 s{}", "M10"), ("chart 7 s{}", "7-unit"), ("chart 8 s{}", "8-unit")]
    lines.append("   seed  " + "".join(f"{label + ' ' + v:17s}" for _, label in cols for v in F.VIEWS))
    for s in SEEDS:
        lines.append(f"   s{s}   " + "".join(f"{share_cell(by[(name.format(s), v)]) if (name.format(s), v) in by else '-':17s}"
                                             for name, _ in cols for v in F.VIEWS).rstrip())
    for name, label in cols:
        meds = {v: [float(np.median(by[(name.format(s), v)])) for s in SEEDS if (name.format(s), v) in by]
                for v in F.VIEWS}
        lines.append(f"   {label}: median over seeds of each code's median, "
                     + ", ".join(f"{v} {median(meds[v]):.2f}" for v in F.VIEWS))
    return lines


def rules(summary=SUMMARY):
    text = "\n".join(summary_lines())
    print(text)
    if summary:
        Path(summary).write_text(text + "\n")


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)
    for name, jobs in (("parity", 4), ("score", 6), ("unique", 6)):
        sub.add_parser(name).add_argument("--jobs", type=int, default=jobs)
    sub.add_parser("rules").add_argument("--summary", type=Path, default=SUMMARY)
    args = parser.parse_args()
    if args.cmd == "parity":
        sys.exit(0 if parity(args.jobs) else 1)
    elif args.cmd == "score":
        score(args.jobs)
    elif args.cmd == "unique":
        unique(args.jobs)
    else:
        rules(args.summary)


if __name__ == "__main__":
    main()
