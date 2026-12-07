"""Stage 135 (rules in HANDOFF section 6, written 5 Dec about 16:55, before its code ran and before any result): how
much of stage 123's synthetic adjustment gap comes from lesion burden? No training; stage 123's 40 codes; on the PC.
The user asked "Is all the synthetic gap really coming from the lesion??".

Stage 123's effect task (eval.causal.tabular_benchmark.benchmark, with the settings saved in its tabular_rbf.json) runs
unchanged; only the adjustment set changes. Each code gets noise columns (placebos), the true burden factor or its own
part, the six other true factors, or all seven, each added column scaled like one of the code's units. Also the true
factors with one left out (the price list). Described: stage 123's discovery run with the same sets, stage 96's kernel
readout per factor, and the codes' covariance spectra.

    python lesion_share.py run OUT_DIR [--jobs 8] [--parts effects discovery readout spectra]
    python lesion_share.py rules OUT_DIR [--summary TXT]
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
D = HERE.parents[1]  # out/burden_feasibility_20261102
S123 = D / "causal" / "stage123"
AE = "ssl_ae_recon_restail_t104_causal_nofield_fixedpos"
C = "ssl_uni_jitter_nopatch_restail_t104_causal_nofield_fixedpos_abl_codebatch_predict1"
GROUPS = (
    ("8", "ae8", f"{AE}_c8_20k_a100", "c8", f"{C}_c8_20k_a100", tuple(range(6, 16))),
    ("10", "ae10", f"{AE}_c10_20k_a100", "p10", f"{C}_c10_20k_a100", tuple(range(66, 76))),
)
VIEWS = ("T1", "FLAIR")
SETS = ("code", "+noise1", "+noise6", "+noise7", "+burden", "+burden_own", "+others", "+all")
DISCOVERY_SETS = ("code", "+noise1", "+burden", "+others", "+all")
BURDEN = "burden"
NOISE_SEED = 135
ALL, HALF = 0.80, 0.50  # rule B
REPLICA_ATE, REPLICA_READOUT = 1e-9, 0.005
PARTS = ("effects", "discovery", "readout", "spectra")


def bundles():
    """Stage 123's score.sh order: each autoencoder code, then the contrastive code of the same seed."""
    paths = {}
    for _, label, prefix, ref, refprefix, seeds in GROUPS:
        for s in seeds:
            paths[f"{label}_s{s}"] = D / "causal" / f"{prefix}_s{s}.npz"
            paths[f"{ref}_s{s}"] = D / "causal" / f"{refprefix}_s{s}.npz"
    return paths


def augment(x, extra):
    """The code with extra columns, each standardized and scaled to the root-mean-square standard deviation of the
    code's units, so the learner's common image scale treats each as one more unit."""
    x = np.asarray(x)
    extra = np.asarray(extra, dtype=np.float64).reshape(len(x), -1)
    unit = float(np.sqrt(np.mean(np.asarray(x, dtype=np.float64).std(0) ** 2)))
    sd = extra.std(0)
    if np.any(sd == 0) or unit == 0:
        raise ValueError("an added column or the code does not vary")
    return np.column_stack((x, (extra - extra.mean(0)) / sd * unit))


def variants(x, z, own, names, noise, which=SETS):
    b = names.index(BURDEN)
    others = [j for j in range(len(names)) if j != b]
    make = {
        "code": lambda: x,
        "+noise1": lambda: augment(x, noise[:, :1]),
        "+noise6": lambda: augment(x, noise[:, :6]),
        "+noise7": lambda: augment(x, noise[:, :7]),
        "+burden": lambda: augment(x, z[:, b]),
        "+burden_own": lambda: augment(x, own[:, b]),
        "+others": lambda: augment(x, z[:, others]),
        "+all": lambda: augment(x, z),
    }
    return {s: make[s]() for s in which}


def expand(arms, z, own, names, which, price_list):
    noise = np.random.default_rng(NOISE_SEED).standard_normal((len(z), 7))
    out = {}
    for key, arm in arms.items():
        for s, x in variants(arm["X"], z, own, names, noise, which).items():
            out[f"{key} | {s}"] = {**arm, "X": x, "width": x.shape[1]}
    if price_list:
        for j, name in enumerate(names):
            x = np.delete(z, j, axis=1)
            out[f"true factors | without {name}"] = {
                "X": x, "kind": "trained", "label": "true factors", "view": "-", "path": "", "width": x.shape[1],
                "meta": {},
            }
    return out


def load():
    import eval.causal.tabular_benchmark as TB

    return TB.load_arms(bundles(), {}, "each", True)


def chunk_run(keys, which, price_list, settings):
    """One worker: reload the bundles, build its arms, run stage 123's benchmark on them."""
    import eval.causal.tabular_benchmark as TB

    z, names, adjacency, arms, identity, own = load()
    mine = {k: v for k, v in expand(arms, z, own, names, which, price_list).items() if k in keys}
    args = argparse.Namespace(**settings, bundles=None, floors=None, out=None, tables_dir=None)
    report = TB.benchmark(z, names, adjacency, mine, identity, own, args)
    return {
        "summary": report["summary"],
        "ates": {k: [run["effects"][k]["ate"] for run in report["runs"]] for k in report["runs"][0]["effects"]},
        "truth": [run["ate_truth"] for run in report["runs"]],
        "readout_r2": report["readout_r2"],
    }


def run_benchmark(settings, which, price_list, jobs):
    from joblib import Parallel, delayed

    z, names, _, arms, _, own = load()
    keys = list(expand(arms, z, own, names, which, price_list))
    chunks = [keys[i :: jobs * 3] for i in range(jobs * 3)]
    parts = Parallel(n_jobs=jobs, backend="loky")(
        delayed(chunk_run)(set(c), which, price_list, settings) for c in chunks if c
    )
    merged = {"settings": settings, "names": names, "summary": {}, "ates": {}, "readout_r2": {}, "truth": None}
    for p in parts:
        for field in ("summary", "ates", "readout_r2"):
            for k, v in p[field].items():
                if k in merged[field] and merged[field][k] != v:
                    raise SystemExit(f"chunks disagree on {k}")
                merged[field][k] = v
        if merged["truth"] is None:
            merged["truth"] = p["truth"]
        elif merged["truth"] != p["truth"]:
            raise SystemExit("chunks disagree on the true effects")
    return merged


def replica_effects(mine, old):
    worst, missing = 0.0, []
    for key in old["runs"][0]["effects"]:
        new = key if key in ("unadjusted", "tabular", "oracle factors") else f"{key} | code"
        if new not in mine["ates"]:
            missing.append(key)
            continue
        for i, run in enumerate(old["runs"]):
            worst = max(worst, abs(mine["ates"][new][i] - run["effects"][key]["ate"]))
    truth = max(abs(a - run["ate_truth"]) for a, run in zip(mine["truth"], old["runs"]))
    return {"largest_ate_gap": worst, "largest_truth_gap": truth, "missing": missing,
            "passes": not missing and max(worst, truth) <= REPLICA_ATE}


def replica_discovery(mine, old):
    differ = []
    for key, row in old["summary"].items():
        new = key if key in ("unadjusted", "tabular", "oracle factors") else f"{key} | code"
        if "image_tabular_f1" in row and mine["summary"][new].get("image_tabular_f1") != row["image_tabular_f1"]:
            differ.append(key)
    return {"differ": differ, "passes": not differ}


def readout_one(path, view):
    sys.path.insert(0, str(D / "causal" / "stage96"))
    import nonlinear_complete as NC
    import own_directions as O
    from sklearn.kernel_ridge import KernelRidge
    from sklearn.model_selection import GridSearchCV, cross_val_predict

    d = np.load(path, allow_pickle=True)
    code = np.asarray(d["emb_view1" if view == "T1" else "emb_view2"], np.float64)
    own = O.standardized(np.asarray(d["z_own"], np.float64))
    predicted = cross_val_predict(GridSearchCV(KernelRidge(kernel="rbf"), NC.GRID, cv=3), O.standardized(code), own,
                                  cv=O.FOLDS)
    per_factor = 1 - np.mean((own - predicted) ** 2, axis=0) / own.var(0)
    return {
        "own_r2": per_factor.tolist(),
        "spectrum": NC.spectrum(own, predicted).tolist(),
        "pair": float(NC.spectrum(own[:, NC.PAIR], predicted[:, NC.PAIR])[-1]),
    }


def run_readout(jobs):
    from joblib import Parallel, delayed

    items = [(label, path, view) for label, path in bundles().items() for view in VIEWS]
    rows = Parallel(n_jobs=jobs, backend="loky")(delayed(readout_one)(path, view) for _, path, view in items)
    out = {}
    for (label, _, view), row in zip(items, rows):
        out.setdefault(label, {})[view] = row
    old = json.loads((S123 / "a.json").read_text())
    gap = max(max(abs(out[k][v]["spectrum"][-1] - old[k][v]["kernel"][0]),
                  abs(out[k][v]["pair"] - old[k][v]["kernel"][1])) for k in out for v in VIEWS)
    return {"codes": out, "replica": {"largest_gap": gap, "passes": gap <= REPLICA_READOUT},
            "complete": {k: old[k]["holds_kernel"] for k in out}}


def run_spectra():
    out = {}
    for label, path in bundles().items():
        d = np.load(path, allow_pickle=True)
        out[label] = {}
        for view, field in zip(VIEWS, ("emb_view1", "emb_view2")):
            eig = np.clip(np.linalg.eigvalsh(np.cov(np.asarray(d[field], np.float64).T)), 0, None)[::-1]
            share = eig / eig.sum()
            nz = share[share > 0]
            out[label][view] = {"shares": share.tolist(), "effective_rank": float(np.exp(-(nz * np.log(nz)).sum())),
                                "smallest_share": float(share[-1])}
    return out


def run(out_dir, jobs, parts):
    out_dir.mkdir(parents=True, exist_ok=True)
    if "effects" in parts:
        t = time.time()
        old = json.loads((S123 / "tabular_rbf.json").read_text())
        effects = run_benchmark(old["settings"], SETS, True, jobs)
        effects["replica"] = replica_effects(effects, old)
        (out_dir / "effects.json").write_text(json.dumps(effects, indent=1) + "\n")
        print(f"effects: {len(effects['summary'])} arms in {time.time() - t:.0f} s; replica {effects['replica']}",
              flush=True)
        if not effects["replica"]["passes"]:
            raise SystemExit("the replica gate fails: stop and report")
    if "discovery" in parts:
        t = time.time()
        old = json.loads((S123 / "tabular_rbfdecoder.json").read_text())
        disc = run_benchmark(old["settings"], DISCOVERY_SETS, False, jobs)
        disc["replica"] = replica_discovery(disc, old)
        (out_dir / "discovery.json").write_text(json.dumps(disc, indent=1) + "\n")
        print(f"discovery: {len(disc['summary'])} arms in {time.time() - t:.0f} s; replica {disc['replica']}",
              flush=True)
    if "readout" in parts:
        t = time.time()
        readout = run_readout(jobs)
        (out_dir / "readout.json").write_text(json.dumps(readout, indent=1) + "\n")
        print(f"readout: {len(readout['codes'])} codes in {time.time() - t:.0f} s; replica {readout['replica']}",
              flush=True)
    if "spectra" in parts:
        (out_dir / "spectra.json").write_text(json.dumps(run_spectra(), indent=1) + "\n")
        print("spectra written", flush=True)


def mean_bias(summary, label, seeds, view, which):
    return float(np.mean([summary[f"{label}_s{s} / {view} | {which}"]["bias"] for s in seeds]))


def verdict(shares):
    if all(b >= ALL for b in shares):
        return "the lesion accounts for the gap"
    if all(b <= HALF for b in shares):
        return "the lesion accounts for half or less"
    return "partly"


def rules(out_dir, summary_path=None):
    e = json.loads((out_dir / "effects.json").read_text())
    s, names = e["summary"], e["names"]
    report = {"replica": e["replica"], "B": {}, "described": {}}
    lines = ["== Stage 135: how much of stage 123's adjustment gap comes from lesion burden? (rbf learner, mean bias)",
             f"   replica (plain codes against stage 123, every task seed): largest ATE gap "
             f"{e['replica']['largest_ate_gap']:.1e}, {'passes' if e['replica']['passes'] else 'FAILS'}"]
    shares = []
    for width, ae, _, ref, _, seeds in GROUPS:
        for view in VIEWS:
            m = {(lab, w): mean_bias(s, lab, seeds, view, w) for lab in (ae, ref) for w in SETS}
            g = m[(ae, "+noise1")] - m[(ref, "+noise1")]
            g0 = m[(ae, "code")] - m[(ref, "code")]
            b = (m[(ae, "+noise1")] - m[(ae, "+burden")]) / g
            shares.append(b)
            row = {
                "G": g, "B": b,
                "B_own": (m[(ae, "+noise1")] - m[(ae, "+burden_own")]) / g,
                "R_others": (m[(ae, "+noise6")] - m[(ae, "+others")]) / g,
                "G_without_placebo": g0, "B_without_placebo": (m[(ae, "code")] - m[(ae, "+burden")]) / g0,
                "bias": {f"{lab} {w}": round(v, 4) for (lab, w), v in m.items()},
            }
            report["B"][f"{width} units {view}"] = row
            lines.append(
                f"-- {width} units, {view}: G {g:+.3f} (plain {g0:+.3f}); B {b:.2f} (own part {row['B_own']:.2f}; "
                f"plain {row['B_without_placebo']:.2f}); others R {row['R_others']:.2f}")
            lines.append(
                "   bias  autoencoder: " + ", ".join(f"{w} {m[(ae, w)]:.3f}" for w in SETS)
                + "\n         contrastive: " + ", ".join(f"{w} {m[(ref, w)]:.3f}" for w in SETS))
    report["verdict"] = verdict(shares)
    lines.append(f"   rule B: {report['verdict']} (B {', '.join(f'{b:.2f}' for b in shares)})")
    oracle = s["oracle factors"]["bias"]
    price = {n: s[f"true factors | without {n}"]["bias"] - oracle for n in names}
    report["described"]["price_list"] = price
    lines.append(f"   price list (true factors without one, bias minus the true factors' {oracle:+.3f}): "
                 + ", ".join(f"{n} {v:+.3f}" for n, v in price.items()))
    lines.append(f"   for scale: tabular alone {s['tabular']['bias']:.3f}, unadjusted {s['unadjusted']['bias']:.3f}")
    if (out_dir / "discovery.json").exists():
        dsc = json.loads((out_dir / "discovery.json").read_text())
        rows = {}
        for width, ae, _, ref, _, seeds in GROUPS:
            for view in VIEWS:
                for lab in (ae, ref):
                    rows[f"{lab} {view}"] = {w: float(np.mean([dsc["summary"][f"{lab}_s{k} / {view} | {w}"]
                                                                ["image_tabular_f1"] for k in seeds]))
                                             for w in DISCOVERY_SETS}
        report["described"]["discovery_f1"] = rows
        lines.append(f"   discovery, image–tabular F1 (rbf decoder; replica "
                     f"{'passes' if dsc['replica']['passes'] else 'FAILS'}), mean over 10 codes:")
        for k, v in rows.items():
            lines.append(f"     {k:10s} " + ", ".join(f"{w} {f:.2f}" for w, f in v.items()))
    if (out_dir / "readout.json").exists():
        rd = json.loads((out_dir / "readout.json").read_text())
        lines.append(f"   own parts read by stage 96's kernel readout, per factor (mean over 10 codes; replica "
                     f"{'passes' if rd['replica']['passes'] else 'FAILS'}, largest gap {rd['replica']['largest_gap']:.4f}):")
        lines.append("     " + " " * 10 + " ".join(f"{n[:9]:>9s}" for n in names) + "   spectrum below .40")
        table = {}
        for width, ae, _, ref, _, seeds in GROUPS:
            for lab in (ae, ref):
                for view in VIEWS:
                    r2 = np.mean([rd["codes"][f"{lab}_s{k}"][view]["own_r2"] for k in seeds], axis=0)
                    low = np.mean([sum(v < 0.40 for v in rd["codes"][f"{lab}_s{k}"][view]["spectrum"]) for k in seeds])
                    table[f"{lab} {view}"] = {"own_r2": dict(zip(names, r2.round(3).tolist())),
                                              "directions_below_40": float(low)}
                    lines.append(f"     {lab + ' ' + view:10s}" + " ".join(f"{v:9.2f}" for v in r2) + f"   {low:.1f}")
        report["described"]["own_parts"] = table
    if (out_dir / "spectra.json").exists() and (out_dir / "readout.json").exists():
        sp = json.loads((out_dir / "spectra.json").read_text())
        complete = rd["complete"]
        rows = {}
        for lab, cond in (("c8", True), ("c8", False), ("ae8", False), ("p10", True), ("ae10", False)):
            seeds = [k for k in dict(label_seeds())[lab] if complete[f"{lab}_s{k}"] == cond]
            if seeds:
                er = [sp[f"{lab}_s{k}"][v]["effective_rank"] for k in seeds for v in VIEWS]
                sm = [sp[f"{lab}_s{k}"][v]["smallest_share"] for k in seeds for v in VIEWS]
                key = f"{lab} {'complete' if cond else 'incomplete'} ({len(seeds)})"
                rows[key] = {"effective_rank": [min(er), float(np.median(er)), max(er)],
                             "smallest_share": [min(sm), float(np.median(sm)), max(sm)]}
                lines.append(f"   covariance, {key}: effective rank {min(er):.2f}–{max(er):.2f} (median "
                             f"{np.median(er):.2f}); smallest eigenvalue share {min(sm):.3f}–{max(sm):.3f}")
        report["described"]["spectra"] = rows
    text = "\n".join(lines)
    print(text)
    (out_dir / "rules.json").write_text(json.dumps(report, indent=1) + "\n")
    if summary_path:
        Path(summary_path).write_text(text + "\n")
    return report


def label_seeds():
    return [(lab, seeds) for _, ae, _, ref, _, seeds in GROUPS for lab in (ae, ref)]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("out", type=Path)
    r.add_argument("--jobs", type=int, default=8)
    r.add_argument("--parts", nargs="+", choices=PARTS, default=list(PARTS))
    q = sub.add_parser("rules")
    q.add_argument("out", type=Path)
    q.add_argument("--summary", type=Path)
    a = p.parse_args()
    if a.cmd == "run":
        run(a.out, a.jobs, a.parts)
    else:
        rules(a.out, a.summary)


if __name__ == "__main__":
    main()
