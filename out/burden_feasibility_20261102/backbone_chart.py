"""Stage 92 B (rules in HANDOFF section 6, written 30 Nov before this code and any result): the backbone's shared part,
charted. No training; a diagnostic, since CCA after training is not the method.

For stage 87's fifteen runs, each view's backbone GAP (64) and the map's raw first spatial moments
(models.moment_pool.spatial_moments, 192), for the 2,000 training and 1,000 test subjects. Chart_check's step 1 on
those 256 features (CCA on the training fitting rows; directions kept by held-out agreement above max(.5, null)), its
chart at 8, 9 and 10 units (5 restarts) with certificates, then on the 1,000 test subjects the hold verdict
(pool_check.score, as every verdict) and the section's N and L (section_readout's readers). Complete = holds and
N >= .948 (stage 91's rule for this bank).

    python backbone_chart.py export OUT_DIR                 # GPU: the features of stage 87's runs
    python backbone_chart.py chart OUT.json FEATURES...     # charts, holds and the section, per run
    python backbone_chart.py report OUT.json...             # rule B and the description

Run from the repo root with PYTHONPATH=out/burden_feasibility_20261102:out/regional_pilot_20261028/shim:.
"""

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
STAGE87 = HERE / "causal" / "stage87"
STAGE91 = HERE / "causal" / "stage91"
UNITS = (8, 9, 10)
RULE_UNITS = 9  # |C| + 1 on the quarter bank
T = 0.948  # stage 91's section threshold for "complete"
WIDE = "c10_scb"
THREADS = int(os.environ.get("THREADS", 3))


def features(gap, moments):
    """(2, n, 64) GAP and (2, n, 192) raw moments -> (2, n, 256): what B charts, per view."""
    return np.concatenate([gap, moments], axis=-1)


def complete(holds, n_mean, t=T):
    return bool(holds) and n_mean >= t


def rule_b(completes):
    n = sum(completes)
    return n, "works" if n >= 8 else "fails" if n <= 5 else "unresolved"


def export(out_dir):
    import code_audit
    import pool_check
    import torch
    import warm

    from models.moment_pool import spatial_moments

    rows = json.loads((STAGE87 / "detect.json").read_text())["rows"]
    out_dir.mkdir(parents=True, exist_ok=True)
    device = warm.pick_device()
    torch.set_num_threads(THREADS)
    for label, row in sorted(rows.items()):
        out = out_dir / f"{label}.npz"
        if out.exists():
            print("reuse", out.name, flush=True)
            continue
        report, model, pool, residual, _ = code_audit.load_run(HERE / "runs" / row["run"], device, trained=True)
        a = report["args"]
        banks = {
            "train": warm.Bank(a["bank"], "train", a["t1key"], residual=residual),
            "test": warm.Bank(a["bank"], "test", a["t1key"], int(a.get("test_subjects", 1000)), residual),
        }
        model.eval()
        arrays = {}
        with torch.no_grad():
            for split, bank in banks.items():
                parts = {"gap": [[], []], "moments": [[], []]}
                for start in range(0, len(bank), 32):
                    h = model._encode(bank.images(np.arange(start, min(start + 32, len(bank))), device), 2, None)
                    for view, part in enumerate(h.chunk(2)):
                        parts["gap"][view].append(part.mean((2, 3, 4)).cpu().numpy())
                        parts["moments"][view].append(spatial_moments(part).cpu().numpy())
                gap, moments = (np.stack([np.concatenate(parts[k][v]) for v in range(2)]) for k in ("gap", "moments"))
                arrays[f"features_{split}"] = features(gap, moments).astype(np.float32)
                arrays[f"gap_{split}"] = gap.astype(np.float32)
        stored = np.load(pool_check.POOL / f"{row['run']}.npz")
        check = max(float(np.abs(arrays[f"gap_{s}"] - stored[f"gap_{s}"]).max()) for s in ("train", "test"))
        meta = {
            "label": label,
            "run": row["run"],
            "holds": row["holds"],
            "cell": row["cell"],
            "bank": a["bank"],
            "gap_check": check,
        }
        np.savez_compressed(out, **arrays, meta=json.dumps(meta))
        print(
            f"EXPORT {label}: features {arrays['features_train'].shape[-1]}; |GAP - stage 87's export| {check:.1e}",
            flush=True,
        )
        del model, pool
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def chart(out, paths, units=UNITS, restarts=5):
    import bank as B
    import chart_check as C
    import pool_check
    import section_check
    import section_readout as SR
    import torch

    torch.set_num_threads(THREADS)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    report = {}
    for path in paths:
        d = np.load(path)
        meta = json.loads(str(d["meta"]))
        bundle = np.load(HERE / "causal" / f"{meta['run']}.npz")
        own, raw = bundle["z_own"].astype(np.float64), bundle["z_content"].astype(np.float64)
        names = json.loads(str(bundle["meta"]))["content_factor_names"]
        stored = np.load(pool_check.POOL / f"{meta['run']}.npz")
        if not np.allclose(stored["zc_test"][:, list(B.CAUSAL_FACTORS)], raw, atol=1e-4):
            raise SystemExit(f"{meta['label']}: the export's test subjects are not the bundle's")
        labels = section_check.sections_of(np.load(section_check.REPO / meta["bank"] / "test_cells.npy", mmap_mode="r"))
        train, test = d["features_train"].astype(np.float64), d["features_test"].astype(np.float64)
        u_train, u_test, fit, held, shared = C.shared_variates(train, test, np.random.default_rng(0))
        row = {
            "meta": meta,
            "shared": {"kept": shared["kept"], "held_agreement": shared["held_agreement"]},
            "charts": {},
        }
        for u in units:
            if u >= shared["kept"]:
                continue
            C.UNITS = u
            fits = [C.fit_chart(u_train, fit, held, r, device) for r in range(restarts)]
            losses = [loss for _, _, loss in fits]
            enc, dec, _ = fits[int(np.argmin(losses))]
            code = C.encode(enc, u_test, device)
            s = C.summarize(pool_check.score(code, own, names, raw))
            n = [SR.svm(code[v], labels) for v in range(2)]
            lin = [SR.logistic(code[v], labels) for v in range(2)]
            row["charts"][str(u)] = {
                "restart_losses": losses,
                "certificate": C.rebuild_certificate(enc, dec, u_test, device),
                "holds": s["holds"],
                "last": s["last"],
                "worst": s["worst"],
                "own_r2": s["own_r2"],
                "N": n,
                "L": lin,
                "complete": complete(s["holds"], float(np.mean(n))),
            }
            c = row["charts"][str(u)]
            print(
                f"{meta['label']}: s {shared['kept']}, {u}-unit backbone chart {'holds' if c['holds'] else 'fails'} "
                f"(last {c['last'][0]:+.2f}/{c['last'][1]:+.2f}), section N {n[0]:.3f}/{n[1]:.3f}, bound "
                f"{c['certificate']['worst_upper95']:.3f}: {'complete' if c['complete'] else 'not complete'}",
                flush=True,
            )
        report[meta["label"]] = row
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=1))


def report_text(paths):
    rows = {}
    for p in paths:
        rows.update(json.loads(Path(p).read_text()))
    stage91 = json.loads((STAGE91 / "scores.json").read_text())
    print("== The backbone's shared part (GAP and raw map moments, both views), charted; test subjects")
    print("   complete = holds and section N >= .948; the code's own verdict (stage 87 holds, stage 91's N) beside it")
    for label, r in sorted(rows.items()):
        code_n = float(np.mean([stage91[label]["views"][v]["accuracy"]["N"] for v in (0, 1)]))
        code_complete = complete(r["meta"]["holds"], code_n)
        cells = []
        for u, c in sorted(r["charts"].items(), key=lambda x: int(x[0])):
            cells.append(
                f"{u}u {'C' if c['complete'] else ('h' if c['holds'] else 'f')} N {np.mean(c['N']):.2f} "
                f"last {min(c['last']):+.2f} bound {c['certificate']['worst_upper95']:.3f}"
            )
        print(
            f"  {label:12s} s {r['shared']['kept']:3d} | code {'complete' if code_complete else 'holds' if r['meta']['holds'] else 'fails'}"
            f" (N {code_n:.2f}) | " + " | ".join(cells)
        )
    wide = [k for k, r in rows.items() if r["meta"]["cell"] == WIDE]
    completes = [rows[k]["charts"].get(str(RULE_UNITS), {}).get("complete", False) for k in wide]
    n, verdict = rule_b(completes)
    print(f"\n== Rule B: the {RULE_UNITS}-unit backbone chart is complete in {n} of {len(wide)} S10cb runs: {verdict}")
    for u in UNITS:
        for cell in (WIDE, "c8_scb"):
            keys = [k for k, r in rows.items() if r["meta"]["cell"] == cell]
            done = [rows[k]["charts"].get(str(u)) for k in keys if str(u) in rows[k]["charts"]]
            if done:
                print(
                    f"  {cell} {u}-unit charts: complete {sum(c['complete'] for c in done)}, hold "
                    f"{sum(c['holds'] for c in done)} of {len(done)}; section N mean "
                    f"{np.mean([np.mean(c['N']) for c in done]):.3f}"
                )


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)
    e = sub.add_parser("export")
    e.add_argument("out_dir", type=Path)
    c = sub.add_parser("chart")
    c.add_argument("out", type=Path)
    c.add_argument("paths", nargs="+")
    r = sub.add_parser("report")
    r.add_argument("paths", nargs="+")
    a = p.parse_args()
    if a.command == "export":
        export(a.out_dir)
    elif a.command == "chart":
        chart(a.out, a.paths)
    else:
        report_text(a.paths)


if __name__ == "__main__":
    sys.exit(main())
