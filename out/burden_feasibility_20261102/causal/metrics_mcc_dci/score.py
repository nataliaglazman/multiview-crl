"""MCC and DCI for the paper's main-bank representations, each beside its untrained floor, with the paper's
completeness verdict. No training; nothing under runs/ or other stages' folders is written.

    python causal/metrics_mcc_dci/score.py OUT_DIR [--jobs N] [--check]

Representations (bank_causal_nofield_fixedpos, |C| = 7; 1,000 test subjects; each view, T1 and FLAIR, scored apart):
  8u recipe holders / failures   matched width, the frozen recipe: stage 64 (PC: s42, s2-s5) and stage 76 B (A100:
                                  s6-s15), grouped by the linear hold rule as stage 96 A2 and HANDOFF's 3 Dec table do
  8u plain InfoNCE               stage 110 (A100: s6-s15)
  10u wide codes                 the frozen recipe at 10 units: stages 64-65 (PC: s42, s2, s3, s5), 85 (s36-s40) and
                                  97 (s66-s75); s4, the one 10-unit code that is incomplete, is its own row
  7u charts at |C|               chart_check.py's non-linear chart of each 10-unit code (stage 82 for s42-s5, 96 for
                                  s36-s40, 97 for s66-s75); s4's chart is its own row
Floors (each code's untrained twin, as run_dci_compare's --floor: the same architecture at its own init, scored by
the identical path): a code's floor is twins.py's bundle (causal_bundle.py --untrained; the PC runs' existing
`.floor.npz`). A chart's floor is its parent's twin as its top-7 shared T1-FLAIR directions, stage 115's
biomarker_graph.shared_directions (the chart step's first stage without its keep test, the user's choice for stage
115's twin), imported here unchanged.

Metric rules: eval/protocol/run_dci_compare.py, called, not re-derived.
  block-MCC   run_dci_compare's mcc_cc: identifiability_metrics.block_mcc (readout code -> factors, 5-fold CV, seeds
              0, 1, 2, Hungarian match on |Pearson|), null run_dci_compare._null_block_mcc (3 row permutations of the
              factors, RandomState(0)). Read with the default probe (ridge: linear) and with --probe-kind kernel (RBF
              kernel ridge, the probe Yao et al. evaluate with).
  per-unit    identifiability_metrics.channel_mcc: the classical MCC, Hungarian match of single units to factors,
  MCC         no readout (Tier 3 in identifiability_metrics: not the theory's claim; no null in the repo).
  DCI         run_dci_compare._score_dci's rule on the content scope (the code's own units x the seven factors, no
              PCA): eval.metrics.dci._compute_dci (gradient-boosted-tree importances; the first 80% of rows fit, the
              rest test) and eval.metrics.dci._null_permuted_dci (3 permutations, RandomState(0)). D (disentanglement)
              and C (DCI's completeness) as _score_dci returns them; I (informativeness) is the same call's
              informativeness_test (mean test R2 of the trees), which _score_dci computes and drops. --check asserts
              that D and C equal _score_dci's on one code.
  Targets     "factors": the seven true factors (z_content, the standard target). "own": their own parts (z_own, each
              factor's exogenous noise), the targets of the paper's completeness rule.
Name clash: DCI's "completeness" (C) asks whether each factor is captured by few units, an arrangement score. The
paper's completeness (column "complete") asks whether every own part can be read from the code at all: stage 96's rule,
both kernel-ridge values (own-parts spectrum's last value and the ventricle-burden worst direction) at least .40 in both
views. The verdicts are read from the stage files that apply that rule (96, 97, 98, 110), not recomputed here.
"""

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
D = HERE.parents[1]
CAUSAL = D / "causal"
CHARTS = CAUSAL / "stage82" / "charts"
FLOORS = HERE / "floors"
for extra in (CAUSAL / "stage112", CAUSAL / "stage115", D):
    if str(extra) not in sys.path:
        sys.path.insert(0, str(extra))

P = "ssl_uni_jitter_nopatch_restail_t104_causal_nofield_fixedpos_abl_codebatch_predict1_"
PLAIN = "ssl_uni_jitter_nopatch_restail_t104_causal_nofield_fixedpos_abl_plain_"
PC = (42, 2, 3, 4, 5)
COLUMNS = [0, 1, 2, 5, 6, 7, 8]  # bank.CAUSAL_FACTORS' keys: a chart file's zc_test columns that bundles keep
VIEWS = ("T1", "FLAIR")
TARGETS = ("factors", "own")
SEEDS, N_NULL, TRAIN_RATIO = (0, 1, 2), 3, 0.8
METRICS = ("mcc_ridge", "mcc_kernel", "mcc_unit", "dci_d", "dci_c", "dci_i")
NULLED = ("mcc_ridge", "mcc_kernel", "dci_d", "dci_c", "dci_i")
GROUPS = {
    "8u_holders": "8u recipe, holders (matched width)",
    "8u_failures": "8u recipe, failures (matched width)",
    "8u_plain": "8u plain InfoNCE (stage 110)",
    "10u": "10u wide codes, complete parents",
    "7u_charts": "7u charts at |C| of those parents",
    "10u_s4": "10u wide code s4 (incomplete parent)",
    "7u_chart_s4": "7u chart of s4",
}


def recipe(units, seed):
    base = f"{P}c{units}_20k"
    if seed == 42:
        return base
    return f"{base}_s{seed}" if seed in PC else f"{base}_a100_s{seed}"


def code_floor(run):
    """A code's untrained twin: the PC runs' existing causal_bundle.py --untrained floor, else twins.py's."""
    old = CAUSAL / f"{run}.floor.npz"
    return old if old.exists() else FLOORS / f"{run}.floor.npz"


def specs():
    out = []
    holders, failures = (2, 3, 5, 6, 10, 11, 12, 13), (42, 4, 7, 8, 9, 14, 15)
    for group, seeds in (("8u_holders", holders), ("8u_failures", failures)):
        for s in seeds:
            run = recipe(8, s)
            out.append(dict(label=f"c8_s{s}", group=group, stage="64" if s in PC else "76 B", seed=s, units=8,
                            kind="bundle", path=CAUSAL / f"{run}.npz", floor=code_floor(run), floor_kind="bundle",
                            verdict=("stage96/a.json", f"{'th' if s in holders else 'tf'}_s{s}")))
    for s in range(6, 16):
        run = f"{PLAIN}c8_20k_a100_s{s}"
        out.append(dict(label=f"plain8_s{s}", group="8u_plain", stage="110", seed=s, units=8, kind="bundle",
                        path=CAUSAL / f"{run}.npz", floor=code_floor(run), floor_kind="bundle",
                        verdict=("stage110/a.json", f"plain8_s{s}")))
    for s in (42, 2, 3, 4, 5, *range(36, 41), *range(66, 76)):
        run = recipe(10, s)
        stage = "64-65" if s in PC else ("85" if s < 66 else "97")
        out.append(dict(label=f"w10_s{s}", group="10u_s4" if s == 4 else "10u", stage=stage, seed=s, units=10,
                        kind="bundle", path=CAUSAL / f"{run}.npz", floor=code_floor(run), floor_kind="bundle",
                        verdict=("stage97/a.json" if s >= 66 else "stage98/wide.json", f"w10_s{s}")))
        if s in PC:
            chart, chart_stage, key = CHARTS / f"c10to7_s{s}_u7.npz", "82", ("cm4_s4" if s == 4 else f"cm_s{s}")
        elif s < 66:
            chart, chart_stage, key = CHARTS / f"s96_c10_acb_s{s}_u7.npz", "96", f"cm_s{s}"
        else:
            chart, chart_stage, key = CHARTS / f"s97_c10_f97_s{s}_u7.npz", "97", f"c7_s{s}"
        out.append(dict(label=f"c7_s{s}", group="7u_chart_s4" if s == 4 else "7u_charts", stage=chart_stage,
                        seed=s, units=7, kind="chart", path=chart, ref=CAUSAL / f"{run}.npz",
                        floor=FLOORS / f"{run}.floor_export.npz", floor_kind="twin_shared",
                        verdict=("stage97/a.json" if s >= 66 else "stage96/a.json", key)))
    return out


def load(spec):
    """Both views of the code and of its floor, the targets, and what the floor was built from."""
    if spec["kind"] == "bundle":
        d = np.load(spec["path"], allow_pickle=True)
        code = (d["emb_view1"], d["emb_view2"])
        z, own = d["z_content"], d["z_own"]
        names = json.loads(str(d["meta"]))["content_factor_names"]
    else:
        c, ref = np.load(spec["path"], allow_pickle=True), np.load(spec["ref"], allow_pickle=True)
        if not np.allclose(c["zc_test"][:, COLUMNS], ref["z_content"], atol=1e-5):
            raise SystemExit(f"{spec['label']}: the chart's test subjects are not its parent bundle's")
        meta = json.loads(str(c["meta"]))
        if meta["parent"] != Path(spec["ref"]).stem or int(meta["units"]) != spec["units"]:
            raise SystemExit(f"{spec['label']}: chart meta {meta} does not name parent {Path(spec['ref']).stem}")
        code = (c["code_test"][0], c["code_test"][1])
        z, own = ref["z_content"], ref["z_own"]
        names = json.loads(str(ref["meta"]))["content_factor_names"]
    info = {}
    if spec["floor_kind"] == "bundle":
        f = np.load(spec["floor"], allow_pickle=True)
        meta = json.loads(str(f["meta"]))
        if not meta.get("untrained") or Path(meta["source_run"]).name != Path(spec["path"]).stem:
            raise SystemExit(f"{spec['label']}: {spec['floor']} is not this run's untrained twin")
        if not (np.allclose(f["z_content"], z) and np.allclose(f["z_own"], own)):
            raise SystemExit(f"{spec['label']}: the floor's test subjects are not the code's")
        floor = (f["emb_view1"], f["emb_view2"])
        info = {"floor": "untrained twin (causal_bundle.py --untrained)", "floor_file": str(spec["floor"])}
    else:
        import biomarker_graph

        e = np.load(spec["floor"], allow_pickle=True)
        if not np.allclose(e["zc_test"][:, COLUMNS], z, atol=1e-5):
            raise SystemExit(f"{spec['label']}: the twin export's test subjects are not the chart's")
        if json.loads(str(e["meta"]))["run"] != Path(spec["ref"]).stem:
            raise SystemExit(f"{spec['label']}: {spec['floor']} is not the parent's twin")
        _, u_test, rho = biomarker_graph.shared_directions(str(spec["floor"]), spec["units"])
        floor = (u_test[0], u_test[1])
        info = {"floor": f"parent's untrained twin, top-{spec['units']} shared T1-FLAIR directions "
                         "(stage 115 biomarker_graph.shared_directions)",
                "floor_file": str(spec["floor"]), "twin_training_canonical_correlations": rho,
                "twin_shared_kept": twin_kept(e)}
    return code, floor, {"factors": z, "own": own}, names, info


def twin_kept(export):
    """Described: how many of the twin's canonical directions chart_check's keep test would keep (the parent's chart
    kept those passing it)."""
    import chart_check

    _, _, _, _, shared = chart_check.shared_variates(export["code_train"].astype(np.float64),
                                                     export["code_test"].astype(np.float64),
                                                     np.random.default_rng(0))
    return shared["kept"]


def score_task(x, z):
    """One code (one view) against one target set: block-MCC (ridge and kernel), per-unit MCC and DCI, with nulls."""
    import eval.protocol.run_dci_compare as R
    from eval.metrics.dci import _compute_dci, _null_permuted_dci
    from eval.metrics.identifiability_metrics import block_mcc, channel_mcc

    x, z = np.asarray(x, dtype=np.float64), np.asarray(z, dtype=np.float64)
    out = {}
    for kind in ("ridge", "kernel"):
        res = block_mcc(x, z, kind=kind, seeds=SEEDS)
        out[f"mcc_{kind}"] = res["mean"]
        out[f"mcc_{kind}_seed_std"] = res["std"]
        out[f"mcc_{kind}_null"] = R._null_block_mcc(x, z, N_NULL, SEEDS, np.random.RandomState(0), kind=kind)
        out[f"mcc_{kind}_per_factor"] = [float(v) for v in res["per_factor"]]
        out[f"mcc_{kind}_assignment_identity"] = res["assignment_identity"]
    unit = channel_mcc(x, z)
    out["mcc_unit"] = unit["mean"]
    out["mcc_unit_per_factor"] = [float(v) for v in unit["per_factor"]]
    out["mcc_unit_assignment_identity"] = unit["assignment_identity"]
    split, types = int(x.shape[0] * TRAIN_RATIO), ["continuous"] * z.shape[1]
    real, detail = _compute_dci(x[:split].T, z[:split].T, x[split:].T, z[split:].T, types, n_jobs=1)
    null = _null_permuted_dci(x, z, split, types, N_NULL, np.random.RandomState(0), n_jobs=1)
    out.update(dci_d=float(real["disentanglement"]), dci_c=float(real["completeness"]),
               dci_i=float(real["informativeness_test"]), dci_d_null=null["disentanglement"],
               dci_c_null=null["completeness"], dci_i_null=null["informativeness_test"],
               dci_i_per_factor=[float(v) for v in detail["per_factor_test"]],
               dci_c_per_factor=[float(v) for v in detail["per_factor_completeness"]],
               dci_d_per_unit=[float(v) for v in detail["per_code_disentanglement"]],
               dci_importance=np.asarray(detail["importance_matrix"]).round(5).tolist())
    return out


def check(spec):
    """D and C here equal run_dci_compare._score_dci's on the same code (content scope, same null seed)."""
    import eval.protocol.run_dci_compare as R

    code, _, targets, _, _ = load(spec)
    x, z = np.asarray(code[0], dtype=np.float64), np.asarray(targets["factors"], dtype=np.float64)
    mine = score_task(x, z)
    reprs = {"stats": {0: (x, None, None, None, {})}}
    theirs = R._score_dci(reprs, 0, 0, z, None, {"stats"}, N_NULL, np.random.RandomState(0),
                          key_prefix="dci_content", train_ratio=TRAIN_RATIO, max_codes=4096)
    pairs = [("dci_d", "dci_content_d"), ("dci_d_null", "dci_content_d_null"), ("dci_c", "dci_content_c"),
             ("dci_c_null", "dci_content_c_null")]
    for a, b in pairs:
        print(f"check {spec['label']} T1 {a}: here {mine[a]:.6f}, _score_dci {theirs[b]:.6f}")
        if not np.isclose(mine[a], theirs[b], rtol=0, atol=1e-12):
            raise SystemExit("D/C differ from run_dci_compare._score_dci")
    print("check passes: D and C are run_dci_compare._score_dci's")


def verdicts(spec, cache={}):
    """The paper's completeness verdict (stage 96's kernel rule) from the stage file that applied it, its path checked
    against the code scored here; every other stage file that read the same file is compared."""
    name, key = spec["verdict"]
    if name not in cache:
        cache[name] = json.loads((CAUSAL / name).read_text())
    row = cache[name][key]
    if Path(row["path"]).name != Path(spec["path"]).name:
        raise SystemExit(f"{spec['label']}: {name}[{key}] read {row['path']}, not {spec['path']}")
    out = {"complete": bool(row["holds_kernel"]), "holds_linear": bool(row["holds_linear"]),
           "kernel_last": [row[v]["kernel"][0] for v in VIEWS], "kernel_pair": [row[v]["kernel"][1] for v in VIEWS],
           "source": f"{name}[{key}]", "agrees_with": [], "disagrees_with": []}
    for other in ("stage96/a.json", "stage97/a.json", "stage98/wide.json", "stage110/a.json", "stage116/main10.json",
                  "stage116/main8recipe.json", "stage116/main8plain.json"):
        if not (CAUSAL / other).exists():
            continue
        if other not in cache:
            cache[other] = json.loads((CAUSAL / other).read_text())
        for k, r in cache[other].items():
            if (other, k) != (name, key) and Path(r["path"]).name == Path(spec["path"]).name:
                (out["agrees_with"] if r["holds_kernel"] == row["holds_kernel"] else out["disagrees_with"]).append(
                    f"{other}[{k}]")
    return out


def summarize_group(rows, view, target):
    """Means and SDs over a group's codes of each metric, code and floor."""
    out = {"n": len(rows), "complete": sum(r["verdict"]["complete"] for r in rows),
           "holds_linear": sum(r["verdict"]["holds_linear"] for r in rows)}
    for m in METRICS:
        for role in ("code", "floor"):
            vals = np.array([r["scores"][view][target][role][m] for r in rows])
            out[f"{m}_{role}"] = float(vals.mean())
            out[f"{m}_{role}_sd"] = float(vals.std(ddof=1)) if len(vals) > 1 else 0.0
        learned = np.array([r["scores"][view][target]["code"][m] - r["scores"][view][target]["floor"][m]
                            for r in rows])
        out[f"{m}_learned"] = float(learned.mean())
        if m in NULLED:
            for role in ("code", "floor"):
                out[f"{m}_{role}_null"] = float(np.mean([r["scores"][view][target][role][f"{m}_null"] for r in rows]))
    return out


def text_table(groups, target):
    head = ("block-MCC lin", "block-MCC rbf", "unit MCC", "DCI D", "DCI C", "DCI I")
    lines = []
    for view in VIEWS:
        lines.append(f"  {view}: each cell = code mean [untrained floor mean]")
        lines.append(f"  {'representation':42s} {'n':>3s} {'complete':>9s} " + " ".join(f"{h:>15s}" for h in head))
        for g, label in GROUPS.items():
            s = groups[g][view][target]
            cells = " ".join(f"{s[m + '_code']:6.3f} [{s[m + '_floor']:5.3f}]" for m in METRICS)
            lines.append(f"  {label:42s} {s['n']:3d} {s['complete']:>4d} of {s['n']:<2d} {cells}")
        lines.append("")
    return lines


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("out_dir", type=Path)
    p.add_argument("--jobs", type=int, default=1)
    p.add_argument("--check", action="store_true", help="only the parity check of D and C against _score_dci")
    a = p.parse_args()
    all_specs = specs()
    if a.check:
        return check(all_specs[0])
    missing = [str(s[k]) for s in all_specs for k in ("path", "floor", "ref") if k in s and not Path(s[k]).exists()]
    if missing:
        raise SystemExit("missing:\n  " + "\n  ".join(missing))

    from joblib import Parallel, delayed

    start = time.time()
    loaded, tasks = {}, []
    for spec in all_specs:
        code, floor, targets, names, info = load(spec)
        loaded[spec["label"]] = (names, info)
        for role, arrays in (("code", code), ("floor", floor)):
            for v, view in enumerate(VIEWS):
                for target in TARGETS:
                    tasks.append(((spec["label"], role, view, target), arrays[v], targets[target]))
    print(f"{len(all_specs)} representations, {len(tasks)} scoring tasks, {a.jobs} workers", flush=True)
    results = Parallel(n_jobs=a.jobs, verbose=5)(delayed(score_task)(x, z) for _, x, z in tasks)
    scores = {}
    for (key, _, _), res in zip(tasks, results):
        label, role, view, target = key
        scores.setdefault(label, {}).setdefault(view, {}).setdefault(target, {})[role] = res
    print(f"scored in {time.time() - start:.0f} s", flush=True)

    rows = []
    for spec in all_specs:
        names, info = loaded[spec["label"]]
        rows.append({**{k: (str(v) if isinstance(v, Path) else v) for k, v in spec.items()}, "factor_names": names,
                     **info, "verdict": verdicts(spec), "scores": scores[spec["label"]]})
    groups = {g: {view: {t: summarize_group([r for r in rows if r["group"] == g], view, t) for t in TARGETS}
                  for view in VIEWS} for g in GROUPS}
    a.out_dir.mkdir(parents=True, exist_ok=True)
    rules = {"source_of_truth": "eval/protocol/run_dci_compare.py", "seeds": SEEDS, "n_null": N_NULL,
             "dci_train_ratio": TRAIN_RATIO, "dci_scope": "content (code units x 7 factors), no PCA, no cap",
             "completeness_rule": "stage 96: kernel-ridge own-parts last value and ventricle-burden worst direction "
                                  ">= .40 in both views (read from the stage files)",
             "name_clash": "DCI's C is not the paper's completeness"}
    (a.out_dir / "mcc_dci.json").write_text(json.dumps({"rules": rules, "groups": groups, "representations": rows},
                                                       indent=1, default=float))
    with open(a.out_dir / "mcc_dci_codes.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        head = ["label", "group", "stage", "seed", "units", "view", "targets", "complete_paper_rule",
                "kernel_last", "kernel_ventricle_burden", "holds_linear_rule"]
        for m in METRICS:
            head += [f"{m}", f"{m}_floor", f"{m}_learned"] + ([f"{m}_null", f"{m}_floor_null"] if m in NULLED else [])
        w.writerow(head)
        for r in rows:
            for v, view in enumerate(VIEWS):
                for t in TARGETS:
                    s = r["scores"][view][t]
                    line = [r["label"], r["group"], r["stage"], r["seed"], r["units"], view, t,
                            r["verdict"]["complete"], round(r["verdict"]["kernel_last"][v], 4),
                            round(r["verdict"]["kernel_pair"][v], 4), r["verdict"]["holds_linear"]]
                    for m in METRICS:
                        line += [round(s["code"][m], 4), round(s["floor"][m], 4), round(s["code"][m] - s["floor"][m], 4)]
                        if m in NULLED:
                            line += [round(s["code"][f"{m}_null"], 4), round(s["floor"][f"{m}_null"], 4)]
                    w.writerow(line)
    with open(a.out_dir / "mcc_dci_table.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        keys = list(next(iter(next(iter(groups.values())).values()))["factors"])
        w.writerow(["group", "representation", "view", "targets", *keys])
        for g, label in GROUPS.items():
            for view in VIEWS:
                for t in TARGETS:
                    s = groups[g][view][t]
                    w.writerow([g, label, view, t, *[round(s[k], 4) if isinstance(s[k], float) else s[k] for k in keys]])
    lines = ["Targets: the seven true factors (z_content)."] + text_table(groups, "factors")
    lines += ["Targets: the factors' own parts (z_own, exogenous noise)."] + text_table(groups, "own")
    (a.out_dir / "table.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
