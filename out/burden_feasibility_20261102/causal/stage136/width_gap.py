"""Stage 136 (rules in HANDOFF section 6, written 5 Dec about 17:08, before its code ran and before any result): does a
16-unit reconstruction code close stage 123's gap? AE16 (stage 123's ae_bank.py and job.sh unchanged at 16 units,
seeds 76-80) against stage 99's contrastive 16-unit codes (C16, the same seeds and GPU type).

score_s136.sh runs the existing tools first (bundles, pool_check.py detect, stage 96's kernel readout, style_audit.py,
the effect benchmark with stage 123's settings, discovery with the rbf decoder). `measure` then adds stage 135's
per-factor own-part readout, its decomposition (noise placebos, burden, the other six factors, all seven) and the
covariance spectra, with the same functions stage 135 used. `rules` reads rules W and K and what is described.

    python width_gap.py measure STAGE_DIR [--jobs 8]
    python width_gap.py rules STAGE_DIR [--summary TXT]
"""

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "stage135"))
import lesion_share as L  # noqa: E402

D = L.D
S123, S135 = L.S123, HERE.parent / "stage135"
GROUPS = (("16", "ae16", f"{L.AE}_c16_20k_a100", "c16", f"{L.C}_c16_20k_a100", tuple(range(76, 81))),)
CLOSES, STAYS = 0.02, 0.08  # rule W
HOLDS, LOSES = 1, 3  # rule K
WEAK = 0.40
VIEWS = L.VIEWS


def bundles(groups=GROUPS):
    """score_s136.sh's order: each autoencoder code, then the contrastive code of the same seed."""
    paths = {}
    for _, label, prefix, ref, refprefix, seeds in groups:
        for s in seeds:
            paths[f"{label}_s{s}"] = D / "causal" / f"{prefix}_s{s}.npz"
            paths[f"{ref}_s{s}"] = D / "causal" / f"{refprefix}_s{s}.npz"
    return paths


def run_names(groups=GROUPS):
    return {f"{label}_s{s}": f"{prefix}_s{s}" for _, label, prefix, ref, refprefix, seeds in groups for s in seeds} | {
        f"{ref}_s{s}": f"{refprefix}_s{s}" for _, label, prefix, ref, refprefix, seeds in groups for s in seeds}


def chunk(groups, keys, which, settings):
    """One worker: stage 123's benchmark on its share of the arms (stage 135's chunk_run, for these bundles)."""
    import eval.causal.tabular_benchmark as TB

    z, names, adjacency, arms, identity, own = TB.load_arms(bundles(groups), {}, "each", True)
    mine = {k: v for k, v in L.expand(arms, z, own, names, which, False).items() if k in keys}
    args = argparse.Namespace(**settings, bundles=None, floors=None, out=None, tables_dir=None)
    report = TB.benchmark(z, names, adjacency, mine, identity, own, args)
    return {
        "summary": report["summary"],
        "ates": {k: [run["effects"][k]["ate"] for run in report["runs"]] for k in report["runs"][0]["effects"]},
        "truth": [run["ate_truth"] for run in report["runs"]],
    }


def run_benchmark(settings, which, jobs, groups=GROUPS):
    import eval.causal.tabular_benchmark as TB
    from joblib import Parallel, delayed

    z, names, _, arms, _, own = TB.load_arms(bundles(groups), {}, "each", True)
    keys = list(L.expand(arms, z, own, names, which, False))
    n = max(1, min(len(keys), jobs * 3))
    parts = Parallel(n_jobs=jobs, backend="loky")(
        delayed(chunk)(groups, set(keys[i::n]), which, settings) for i in range(n) if keys[i::n]
    )
    merged = {"settings": settings, "names": names, "summary": {}, "ates": {}, "truth": None}
    for p in parts:
        for field in ("summary", "ates"):
            for k, v in p[field].items():
                if k in merged[field] and merged[field][k] != v:
                    raise SystemExit(f"chunks disagree on {k}")
                merged[field][k] = v
        if merged["truth"] is None:
            merged["truth"] = p["truth"]
        elif merged["truth"] != p["truth"]:
            raise SystemExit("chunks disagree on the true effects")
    return merged


def measure(stage, jobs, groups=GROUPS):
    from joblib import Parallel, delayed

    stage = Path(stage)
    t = time.time()
    plain = json.loads((stage / "tabular_rbf.json").read_text())
    reference = json.loads((S123 / "tabular_rbf.json").read_text())["settings"]
    if plain["settings"] != reference:
        raise SystemExit("the effect run's settings are not stage 123's")
    effects = run_benchmark(plain["settings"], L.SETS, jobs, groups)
    effects["replica"] = L.replica_effects(effects, plain)  # the plain sets against score_s136.sh's CLI run
    (stage / "effects.json").write_text(json.dumps(effects, indent=1) + "\n")
    print(f"decomposition: {len(effects['summary'])} arms in {time.time() - t:.0f} s; replica {effects['replica']}",
          flush=True)
    if not effects["replica"]["passes"]:
        raise SystemExit("the decomposition's plain codes differ from the CLI run: stop and report")
    t = time.time()
    items = [(label, path, view) for label, path in bundles(groups).items() for view in VIEWS]
    rows = Parallel(n_jobs=jobs, backend="loky")(delayed(L.readout_one)(path, view) for _, path, view in items)
    codes = {}
    for (label, _, view), row in zip(items, rows):
        codes.setdefault(label, {})[view] = row
    kernel = json.loads((stage / "a.json").read_text())
    gap = max(max(abs(codes[k][v]["spectrum"][-1] - kernel[k][v]["kernel"][0]),
                  abs(codes[k][v]["pair"] - kernel[k][v]["kernel"][1])) for k in codes for v in VIEWS)
    readout = {"codes": codes, "replica": {"largest_gap": gap, "passes": gap <= L.REPLICA_READOUT},
               "complete": {k: kernel[k]["holds_kernel"] for k in codes}}
    (stage / "readout.json").write_text(json.dumps(readout, indent=1) + "\n")
    print(f"readout: {len(codes)} codes in {time.time() - t:.0f} s; against stage 96's measure {readout['replica']}",
          flush=True)
    spectra = {}
    for label, path in bundles(groups).items():
        d = np.load(path, allow_pickle=True)
        spectra[label] = {}
        for view, field in zip(VIEWS, ("emb_view1", "emb_view2")):
            eig = np.clip(np.linalg.eigvalsh(np.cov(np.asarray(d[field], np.float64).T)), 0, None)[::-1]
            share = eig / eig.sum()
            nz = share[share > 0]
            spectra[label][view] = {"effective_rank": float(np.exp(-(nz * np.log(nz)).sum())),
                                    "smallest_share": float(share[-1])}
    (stage / "spectra.json").write_text(json.dumps(spectra, indent=1) + "\n")


def rule_w(gaps):
    if all(g <= CLOSES for g in gaps):
        return "width closes the gap"
    if all(g >= STAYS for g in gaps):
        return "width does not close it"
    return "partly"


def rule_k(median_weak):
    if median_weak <= HOLDS:
        return "the autoencoder holds the content at 16 units"
    if median_weak >= LOSES:
        return "it still loses three"
    return "partly"


def reading(w, k):
    if w == "width closes the gap" and k == "the autoencoder holds the content at 16 units":
        return "stage 123's gap was width: at |C| + 1 to + 3 reconstruction lacks room because it keeps style"
    if w == "width does not close it" and k == "it still loses three":
        return "the objective, not the width"
    return "mixed"


def style_excess(row):
    """As stage 123's summary.py: the largest own-style R2 above the other view's at the same latent (ridge, code)."""
    return max(o - n for view in ("t1", "flair") for o, n in zip(row["read"][view]["code"]["own"],
                                                                  row["read"][view]["code"]["other"]))


def rules(stage, summary_path=None, groups=GROUPS):
    stage = Path(stage)
    load = lambda name: json.loads((stage / name).read_text())  # noqa: E731
    rbf, readout = load("tabular_rbf.json")["summary"], load("readout.json")
    (_, ae, _, ref, _, seeds), = groups
    report, lines = {}, ["== Stage 136: does a 16-unit reconstruction code close stage 123's gap? (AE16 against "
                         "stage 99's C16, seeds 76-80)"]
    gaps, cells = [], []
    for v in VIEWS:
        b_ae = statistics.mean(rbf[f"{ae}_s{s} / {v}"]["bias"] for s in seeds)
        b_ref = statistics.mean(rbf[f"{ref}_s{s} / {v}"]["bias"] for s in seeds)
        gaps.append(b_ae - b_ref)
        cells.append(f"{v} {b_ae:.3f} against {b_ref:.3f} ({b_ae - b_ref:+.3f})")
    report["W"] = {"gaps": gaps, "verdict": rule_w(gaps)}
    lines.append("-- Rule W, mean effect bias (rbf learner), AE16 − C16: " + "; ".join(cells))
    lines.append(f"   rule W: {report['W']['verdict']} (stage 123: +.10 to +.13 at 8 and 10 units)")
    weak = [sum(x < WEAK for x in readout["codes"][f"{ae}_s{s}"][v]["spectrum"]) for s in seeds for v in VIEWS]
    weak_ref = [sum(x < WEAK for x in readout["codes"][f"{ref}_s{s}"][v]["spectrum"]) for s in seeds for v in VIEWS]
    report["K"] = {"counts": weak, "median": statistics.median(weak), "verdict": rule_k(statistics.median(weak)),
                   "reference_counts": weak_ref}
    lines.append(f"-- Rule K, own-part directions below .40 per AE16 code and view: {weak} (median "
                 f"{report['K']['median']:g}); C16 {weak_ref}")
    lines.append(f"   rule K: {report['K']['verdict']} (stage 135: three in every 8- and 10-unit autoencoder code)")
    report["reading"] = reading(report["W"]["verdict"], report["K"]["verdict"])
    lines.append(f"   reading: {report['reading']}")
    lines.append(f"   replicas: decomposition against the CLI run "
                 f"{'passes' if load('effects.json')['replica']['passes'] else 'FAILS'}; per-factor readout against "
                 f"stage 96's measure {'passes' if readout['replica']['passes'] else 'FAILS'}")
    names = load("effects.json")["names"]
    old = json.loads((S135 / "readout.json").read_text())["codes"]
    lines.append("-- Described: own parts per factor, kernel readout (mean over codes)")
    lines.append("     " + " " * 11 + " ".join(f"{n[:9]:>9s}" for n in names) + "   below .40")
    table = {}
    for lab, lab_seeds, source in (("ae8", range(6, 16), old), ("ae10", range(66, 76), old),
                                   (ae, seeds, readout["codes"]), ("p10", range(66, 76), old),
                                   (ref, seeds, readout["codes"])):
        for v in VIEWS:
            r2 = np.mean([source[f"{lab}_s{s}"][v]["own_r2"] for s in lab_seeds], axis=0)
            low = np.mean([sum(x < WEAK for x in source[f"{lab}_s{s}"][v]["spectrum"]) for s in lab_seeds])
            table[f"{lab} {v}"] = {"own_r2": dict(zip(names, np.round(r2, 3).tolist())), "below": float(low)}
            lines.append(f"     {lab + ' ' + v:11s}" + " ".join(f"{x:9.2f}" for x in r2) + f"   {low:.1f}")
    report["own_parts"] = table
    kernel = load("a.json")
    lines.append(f"-- Described: complete codes (stage 96's kernel rule): AE16 "
                 f"{sum(bool(kernel[f'{ae}_s{s}']['holds_kernel']) for s in seeds)} of 5, C16 "
                 f"{sum(bool(kernel[f'{ref}_s{s}']['holds_kernel']) for s in seeds)} of 5")
    names_run = run_names(groups)
    if (stage / "style.json").exists():
        style = load("style.json")
        st = {lab: [style_excess(style[names_run[f"{lab}_s{s}"]]) for s in seeds] for lab in (ae, ref)}
        report["style"] = st
        lines.append(f"-- Described: style, largest own-style excess per code: AE16 median "
                     f"{statistics.median(st[ae]):.2f} ({min(st[ae]):.2f}-{max(st[ae]):.2f}); C16 median "
                     f"{statistics.median(st[ref]):.2f} (stage 123: autoencoders .84, contrastive .01-.02)")
    if (stage / "tabular_rbfdecoder.json").exists():
        dec = load("tabular_rbfdecoder.json")["summary"]
        f1 = {lab: [statistics.mean(dec[f"{lab}_s{s} / {v}"]["image_tabular_f1"] for s in seeds) for v in VIEWS]
              for lab in (ae, ref)}
        report["discovery_f1"] = f1
        lines.append(f"-- Described: discovery image–tabular F1 (rbf decoder): AE16 {f1[ae][0]:.2f} / {f1[ae][1]:.2f}, "
                     f"C16 {f1[ref][0]:.2f} / {f1[ref][1]:.2f} (stage 123: autoencoders .59–.62, contrastive .92–.95)")
    eff = load("effects.json")["summary"]
    dec_rows = {}
    for v in VIEWS:
        m = {(lab, w): statistics.mean(eff[f"{lab}_s{s} / {v} | {w}"]["bias"] for s in seeds)
             for lab in (ae, ref) for w in L.SETS}
        g = m[(ae, "+noise1")] - m[(ref, "+noise1")]
        row = {"G": g, "bias": {f"{lab} {w}": round(x, 4) for (lab, w), x in m.items()}}
        if abs(g) > 1e-9:
            row.update(B=(m[(ae, "+noise1")] - m[(ae, "+burden")]) / g,
                       B_own=(m[(ae, "+noise1")] - m[(ae, "+burden_own")]) / g,
                       R_others=(m[(ae, "+noise6")] - m[(ae, "+others")]) / g)
        dec_rows[v] = row
        lines.append(f"-- Described: decomposition, {v}: " + ", ".join(f"AE16 {w} {m[(ae, w)]:.3f}" for w in L.SETS))
        lines.append("     " + ", ".join(f"C16 {w} {m[(ref, w)]:.3f}" for w in L.SETS)
                     + (f"; B {row['B']:.2f}, own part {row['B_own']:.2f}, others {row['R_others']:.2f}"
                        if "B" in row else ""))
    report["decomposition"] = dec_rows
    p10 = json.loads((S123 / "tabular_rbf.json").read_text())["summary"]
    b_p10 = [statistics.mean(p10[f"p10_s{s} / {v}"]["bias"] for s in range(66, 76)) for v in VIEWS]
    b_ae = [statistics.mean(rbf[f"{ae}_s{s} / {v}"]["bias"] for s in seeds) for v in VIEWS]
    report["against_p10"] = {"ae16": b_ae, "p10": b_p10}
    lines.append(f"-- Described: AE16 against stage 97's 10-unit contrastive codes: {b_ae[0]:.3f} / {b_ae[1]:.3f} "
                 f"against {b_p10[0]:.3f} / {b_p10[1]:.3f}")
    if (stage / "spectra.json").exists():
        sp = load("spectra.json")
        er = {lab: [sp[f"{lab}_s{s}"][v]["effective_rank"] for s in seeds for v in VIEWS] for lab in (ae, ref)}
        report["effective_rank"] = er
        lines.append(f"-- Described: covariance effective rank: AE16 median {statistics.median(er[ae]):.2f}, C16 "
                     f"median {statistics.median(er[ref]):.2f} (stage 135: 8-10-unit autoencoders 3.2-4.2)")
    curves = []
    for s in seeds:
        log = D / "logs" / f"{names_run[f'{ae}_s{s}']}.log"
        steps = [x for x in log.read_text().splitlines() if x.startswith("step")] if log.exists() else []
        curves.append(f"s{s}: {steps[-1][:90] if steps else 'no step lines'}")
    report["training"] = curves
    lines.append("-- Described: last logged step per AE16 run: " + " | ".join(curves))
    text = "\n".join(lines)
    print(text)
    (stage / "rules.json").write_text(json.dumps(report, indent=1, default=float) + "\n")
    if summary_path:
        Path(summary_path).write_text(text + "\n")
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("measure")
    m.add_argument("stage", type=Path)
    m.add_argument("--jobs", type=int, default=8)
    r = sub.add_parser("rules")
    r.add_argument("stage", type=Path)
    r.add_argument("--summary", type=Path)
    a = p.parse_args()
    if a.cmd == "measure":
        measure(a.stage, a.jobs)
    else:
        rules(a.stage, a.summary)


if __name__ == "__main__":
    main()
