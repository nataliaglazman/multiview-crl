"""Stage 89 (no training; rules in HANDOFF section 6, written 27 Nov before this code and any result): parts B and D,
and part C's lesion centre.

B  The chart width's threshold band. Per parent, the thresholds t at which "the smallest charted width whose
   worst-direction 95% bound is at most t" gives the same width as t = .10: from its bound at that width up to its
   lowest bound at any narrower charted width. Per family (one bank, one parent width), the band common to its holding
   parents. Rule, per family whose holding parents all read |C|: the .10 bound is not tuned if the common band
   contains .05 to .15.
D  Cross-width completeness. q(A | B) of panel_check.pair_matrix (least squares plus RBF kernel ridge from A's shared
   variates to B's other view's, worst direction, against B's own other view) for every code A of a bank's width sweep
   against each of its three 16-unit codes B (B != A). A's score is the minimum over the Bs, a width's score its best
   seed's; k_D is the smallest width whose score is within 5% of the range (the narrowest width's score to the
   highest) below the highest. Rule, per bank: passes if k_D is within one unit of |C| + 1.
C  (described) The lesion centre, 3 of the drawn bank's 10 latents, read from each charted parent's code and chart:
   5-fold R2 on the 1,000 test subjects (panel_check.LooKernel: least squares plus RBF kernel ridge), mean over x, y, z.

    python width_checks.py OUT.json > width_checks.txt

Run from the repo root with PYTHONPATH=out/burden_feasibility_20261102:out/regional_pilot_20261028/shim:.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

import batch_price
import panel_check

HERE = Path(__file__).resolve().parent
CAUSAL = HERE / "causal"
STAGE = CAUSAL / "stage89"
FIXED = "ssl_uni_jitter_nopatch_restail_t104_causal_nofield_fixedpos_abl_codebatch_predict1"
DRAWN = "ssl_uni_jitter_nopatch_restail_t104_causal_nofield_abl_codebatch_predict1"
SEEDS = (42, 3, 4)
BANKS = {
    "fixed": {"prefix": FIXED, "widths": (4, 5, 6, 7, 8, 9, 10, 12, 16), "latents": 7, "local": (4, 5, 6, 7, 8, 9, 10)},
    "drawn": {"prefix": DRAWN, "widths": (4, 6, 8, 9, 10, 11, 12, 14, 16), "latents": 10, "local": ()},
}
WIDEST = 16
FRAC = 0.05
BAND = (0.05, 0.15)
BOUND = panel_check.WIDTH_BOUND


def suffix(seed):
    return "" if seed == 42 else f"_s{seed}"


def export_path(bank, width, seed):
    spec = BANKS[bank]
    name = f"{spec['prefix']}_c{width}_20k{suffix(seed)}"
    folder = STAGE / "pool74" if width in spec["local"] else CAUSAL / "pool"
    return folder / f"{name}.npz", name


def load_codes(bank):
    """label -> (code_train, code_test), each export checked to be the named run on the named bank."""
    codes = {}
    for width in BANKS[bank]["widths"]:
        for seed in SEEDS:
            path, name = export_path(bank, width, seed)
            d = np.load(path)
            meta = json.loads(str(d["meta"]))
            fixed = "fixedpos" in meta["bank"]
            if meta["run"] != name or fixed != (bank == "fixed") or d["code_train"].shape[-1] != width:
                raise SystemExit(f"{path}: not {name} on the {bank} bank at {width} units ({meta})")
            codes[f"c{width}_s{seed}"] = (d["code_train"], d["code_test"])
    return codes


def cross_width(bank):
    codes = load_codes(bank)
    widest = [f"c{WIDEST}_s{s}" for s in SEEDS]
    pairs = [(a, b) for a in codes for b in widest if a != b]
    print(f"{bank}: {len(codes)} codes, {len(pairs)} pairs", file=sys.stderr, flush=True)
    q, by_view, ceiling, kept, _ = panel_check.pair_matrix(codes, pairs)
    scores = {a: min(q[(a, b)] for b in widest if b != a) for a in codes}
    widths = BANKS[bank]["widths"]
    best = {w: max(scores[f"c{w}_s{s}"] for s in SEEDS) for w in widths}
    hi, lo = max(best.values()), best[widths[0]]
    threshold = hi - FRAC * (hi - lo)
    k_d = next(w for w in widths if best[w] >= threshold)
    target = BANKS[bank]["latents"] + 1
    return {
        "scores": scores,
        "q": {f"{a}|{b}": v for (a, b), v in q.items()},
        "q_by_view": {f"{a}|{b}": v for (a, b), v in by_view.items()},
        "ceiling": ceiling,
        "kept": kept,
        "best": best,
        "threshold": threshold,
        "k_D": k_d,
        "target": target,
        "verdict": "passes" if abs(k_d - target) <= 1 else "fails",
    }


def chart_rows(paths):
    """label -> chart_check row, over several reports."""
    rows = {}
    for path in paths:
        rows.update(json.loads(Path(path).read_text()))
    return rows


def families():
    """family -> {parent: {"holds": bool, "bounds": {units: worst 95% bound}}}, with |C| per family."""
    out = {}
    # stage 84 B's 10-unit parents (restated): 5 and 6 units from stage 84, 7 and 8 from stage 82b's certificates
    c10 = {}
    sources = {5: [CAUSAL / "stage84" / "chart_u5.json"], 6: [CAUSAL / "stage84" / "chart_u6.json"],
               7: [CAUSAL / "stage82" / "cert_u7a.json", CAUSAL / "stage82" / "cert_u7b.json"],
               8: [CAUSAL / "stage82" / "cert_u8a.json", CAUSAL / "stage82" / "cert_u8b.json"]}
    for units, paths in sources.items():
        for row in chart_rows(paths).values():
            run = row["run"]
            seed = int(run.rsplit("_s", 1)[1]) if run.rsplit("_", 1)[1].startswith("s") else 42
            p = c10.setdefault(f"s{seed}", {"holds": bool(row["parent"]["holds"]), "bounds": {}, "chart_holds": {}})
            p["bounds"][units] = row["certificate"]["worst_upper95"]
            p["chart_holds"][units] = bool(row["chart"]["holds"])
    out["fixed c10 (stage 84 B, restated)"] = (7, c10)
    for part, bank, latents, widths, units in (("a", "fixed", 7, (12, 16), (6, 7, 8, 9)),
                                                ("c", "drawn", 10, (12, 14, 16), (9, 10, 11))):
        rows = {}
        for u in units:
            path = STAGE / f"chart_{part}_u{u}.json"
            if path.exists():
                rows[u] = chart_rows([path])
        for w in widths:
            fam = {}
            for u, report in rows.items():
                for seed in SEEDS:
                    row = report.get(f"{part}{w}_u{u}_s{seed}")
                    if row is None:
                        continue
                    p = fam.setdefault(f"s{seed}", {"holds": bool(row["parent"]["holds"]), "bounds": {}, "chart_holds": {}})
                    p["bounds"][u] = row["certificate"]["worst_upper95"]
                    p["chart_holds"][u] = bool(row["chart"]["holds"])
            if fam:
                out[f"{bank} c{w} ({part.upper()})"] = (latents, fam)
    return out


def rule_width(bounds, t=BOUND):
    ok = [u for u in sorted(bounds) if bounds[u] <= t]
    return min(ok) if ok else max(bounds)


def band(bounds):
    """The thresholds that give the same width as .10: [bound at that width, lowest bound at any narrower width)."""
    w = rule_width(bounds)
    if bounds[w] > BOUND:
        return w, None
    narrower = [bounds[u] for u in bounds if u < w]
    return w, (bounds[w], min(narrower) if narrower else None)


def bands():
    out = {}
    for name, (latents, fam) in families().items():
        rows = {}
        for parent, p in sorted(fam.items()):
            w, b = band(p["bounds"])
            rows[parent] = {**p, "width": w, "band": b}
        holders = [r for r in rows.values() if r["holds"]]
        all_c = bool(holders) and all(r["width"] == latents and r["band"] is not None for r in holders)
        common, verdict = None, "described (its holding parents do not all read |C|)"
        if all_c:
            lower = max(r["band"][0] for r in holders)
            uppers = [r["band"][1] for r in holders if r["band"][1] is not None]
            upper = min(uppers) if uppers else None
            common = (lower, upper)
            contains = lower <= BAND[0] and (upper is None or upper > BAND[1])
            verdict = "passes (.05-.15 inside)" if contains else "fails"
        out[name] = {"latents": latents, "parents": rows, "common": common, "verdict": verdict}
    return out


def lesion_centre():
    """Part C, described: the lesion centre read from each charted drawn-bank parent's code and its charts."""
    cells = np.load(HERE / "bank_causal_nofield" / "test_cells.npy", mmap_mode="r")
    centre = batch_price.lesion_centroid(cells)
    out = {}
    folds = np.array_split(np.random.default_rng(0).permutation(len(centre)), 5)

    def r2(code):
        pred = np.zeros_like(centre)
        for k, test in enumerate(folds):
            train = np.concatenate([f for j, f in enumerate(folds) if j != k])
            model = panel_check.LooKernel(code[train], code[test])
            pred[test] = model.predict(centre[train])[0]
        resid = ((centre - pred) ** 2).sum(0)
        total = ((centre - centre.mean(0)) ** 2).sum(0)
        return float(np.mean(1 - resid / total))

    for w in (12, 14, 16):
        for seed in SEEDS:
            path, name = export_path("drawn", w, seed)
            d = np.load(path)
            if len(d["code_test"][0]) != len(centre):
                raise SystemExit(f"{name}: {len(d['code_test'][0])} test codes, {len(centre)} lesion centres")
            row = {"parent": [r2(d["code_test"][v].astype(np.float64)) for v in range(2)]}
            for u in (9, 10, 11):
                chart = STAGE / "charts" / f"c{w}_u{u}_s{seed}_u{u}.npz"
                if chart.exists():
                    c = np.load(chart)["code_test"]
                    row[f"chart{u}"] = [r2(c[v].astype(np.float64)) for v in range(2)]
            out[f"c{w}_s{seed}"] = row
    return out


def report_bands(b):
    lines = ["== B. Threshold bands of the chart's width rule (worst-direction 95% bound; rule .10)"]
    for name, fam in b.items():
        lines.append(f"  {name} (|C| = {fam['latents']}): {fam['verdict']}"
                     + (f"; common band [{fam['common'][0]:.3f}, "
                        + (f"{fam['common'][1]:.3f})" if fam["common"][1] is not None else "open above)")
                        if fam["common"] else ""))
        for parent, r in fam["parents"].items():
            bounds = "  ".join(f"{u}: {r['bounds'][u]:.3f}{'' if r['chart_holds'][u] else '*'}"
                               for u in sorted(r["bounds"]))
            bd = r["band"]
            bd_txt = "no bound at or under .10" if bd is None else (
                f"band [{bd[0]:.3f}, " + (f"{bd[1]:.3f})" if bd[1] is not None else "open above)"))
            lines.append(f"    {parent:4s} parent {'holds' if r['holds'] else 'fails'}  {bounds}  -> width {r['width']}"
                         f"  {bd_txt}")
    lines.append("  (* = the chart at that width fails the hold rule)")
    return lines


def report_part_a(b):
    lines = ["== A. The chart's width from too-wide parents (fixed bank): rule A"]
    holders = [(name, p, r) for name in ("fixed c12 (A)", "fixed c16 (A)") if name in b
               for p, r in b[name]["parents"].items() if r["holds"]]
    at7 = sum(r["width"] == 7 for _, _, r in holders)
    n = len(holders)
    verdict = "works" if n and at7 == n else "fails" if at7 <= 3 else "unresolved"
    lines.append(f"  width 7 in {at7} of {n} holding parents: {verdict}" + ("" if n == 5 else "  (expected 5 holders)"))
    return lines, {"at7": at7, "holders": n, "verdict": verdict}


def report_part_c(b):
    lines = ["== C. The chart's width on the drawn bank (|C| = 10): rule C"]
    fam = b.get("drawn c12 (C)")
    if not fam:
        return lines + ["  no 12-unit charts"], None
    holders = [r for r in fam["parents"].values() if r["holds"]]
    at10 = sum(r["width"] == 10 for r in holders)
    verdict = ("described only (no holding 12-unit parent)" if not holders else
               "works" if at10 == len(holders) else "fails" if at10 == 0 else "unresolved")
    lines.append(f"  width 10 in {at10} of {len(holders)} holding 12-unit parents: {verdict}")
    for name in ("drawn c14 (C)", "drawn c16 (C)"):
        if name in b:
            hs = [r for r in b[name]["parents"].values() if r["holds"]]
            lines.append(f"  described, {name}: width 10 in {sum(r['width'] == 10 for r in hs)} of {len(hs)} holding parents")
    return lines, {"at10": at10, "holders": len(holders), "verdict": verdict}


def report_d(bank, r):
    lines = [f"== D. Cross-width completeness, {bank} bank (|C| + 1 = {r['target']})"]
    lines.append("  width  best   " + "  ".join(f"s{s:<5d}" for s in SEEDS))
    for w in BANKS[bank]["widths"]:
        lines.append(f"  {w:5d}  {r['best'][w]:.3f}  " + "  ".join(f"{r['scores'][f'c{w}_s{s}']:.3f}" for s in SEEDS))
    lines.append(f"  threshold {r['threshold']:.3f} (5% of the range below the highest) -> k_D = {r['k_D']}: "
                 f"{r['verdict']} (|k_D - {r['target']}| <= 1)")
    lines.append("  ceilings (B's own other view, worst direction, T1 / FLAIR): "
                 + "  ".join(f"{b}: {c[0]:.2f}/{c[1]:.2f}" for b, c in sorted(r["ceiling"].items())))
    return lines


def main():
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("--skip-d", action="store_true", help="bands and the lesion centre only")
    p.add_argument("--d-only", action="store_true", help="part D alone (it needs no chart)")
    a = p.parse_args()
    report, lines = {}, []
    if a.d_only:
        report["D"] = {}
        for bank in BANKS:
            r = cross_width(bank)
            report["D"][bank] = r
            lines += [""] + report_d(bank, r)
        print("\n".join(lines))
        a.out.write_text(json.dumps(report, indent=1, default=lambda x: x.tolist() if hasattr(x, "tolist") else str(x)))
        return
    b = bands()
    report["bands"] = b
    lines += report_bands(b)
    part_a, report["A"] = report_part_a(b)
    part_c, report["C"] = report_part_c(b)
    lines += [""] + part_a + [""] + part_c
    report["lesion_centre"] = lesion_centre()
    lines += ["", "== C, described: lesion centre R2 (mean of x, y, z; T1 / FLAIR) from each drawn-bank parent and chart"]
    for label, row in report["lesion_centre"].items():
        lines.append(f"  {label:7s} " + "  ".join(f"{k} {v[0]:.2f}/{v[1]:.2f}" for k, v in row.items()))
    if not a.skip_d:
        report["D"] = {}
        for bank in BANKS:
            r = cross_width(bank)
            report["D"][bank] = r
            lines += [""] + report_d(bank, r)
    print("\n".join(lines))
    a.out.write_text(json.dumps(report, indent=1, default=lambda x: x.tolist() if hasattr(x, "tolist") else str(x)))


if __name__ == "__main__":
    main()
