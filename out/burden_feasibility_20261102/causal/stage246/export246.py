"""Stage 246's export (rules in causal/stage246/NOTES.md): stage 233's export233.py with stage 246's copy of warm.py
(stage90/adni_width.py's export, unchanged). For a run trained with --extra-bank, the gauge the export recomputes over
the clean training images (stage 73) is recomputed over all of the run's training rows (the bank's training split and
the extra bank's rows), after the extra bank's digest is checked against the one the run recorded. Codes are still
written for every subject of the bank's splits, in the bank's order; no extra row is exported. A run without
--extra-bank exports as export233.py does (stage 220's export220.py for a run on the whole training split).

With --extra-codes, the run's codes of the bank's training rows and of every row of an extra bank, both views, with the
gauge the run's exports use (all of its training rows for a run with --extra-bank, the bank's training split for one
without), for the cohort readability (described in the rules). These are per-person codes: written on the cluster only.

  python export246.py OUT_DIR RUN
  python export246.py --extra-codes OUT.npz RUN EXTRA_BANK

Run with this folder first on PYTHONPATH (warm and extra246 are this stage's), then stage90 (adni_width) and the stage
root.
"""

import json
import sys
from pathlib import Path

import extra246
import warm


def extra_of(run):
    """The run's extra bank record (None for a run without --extra-bank), its digest checked against the bank."""
    report = json.loads((Path(run) / "report.json").read_text())
    info = report.get("extra_bank")
    if info is None:
        if report["args"].get("extra_bank", "None") != "None":
            raise SystemExit(f"{run}: trained with --extra-bank but its report holds no extra_bank record")
        return None
    rows, digest, _ = extra246.bank_digest(info["dir"], report["args"]["t1key"])
    if digest != info["sha256"] or rows != info["rows"]:
        raise SystemExit(f"{info['dir']}: {rows} rows, sha256 {digest[:12]}; the run recorded {info['rows']}, "
                         f"{info['sha256'][:12]}")
    return info


def patch(info, bank, t1key, residual):
    """warm.recalibrated_pool over the bank's training split and the extra rows in place of the training split."""
    original = warm.recalibrated_pool

    def on_all_rows(model, pool, train_bank, device, batch=32):
        joined = warm.JoinedBank(warm.Bank(bank, "train", t1key, residual=residual, real=True),
                                 warm.Bank(info["dir"], "train", t1key, residual=residual, real=True))
        if len(joined) != info["main_rows"] + info["rows"]:
            raise SystemExit(f"the joined training set has {len(joined)} rows, the run trained on "
                             f"{info['main_rows'] + info['rows']}")
        print(f"gauge recomputed over all {len(joined)} training rows ({info['main_rows']} of the bank, "
              f"{info['rows']} extra; the bank's split alone has {len(train_bank)})", flush=True)
        return original(model, pool, joined, device, batch)

    warm.recalibrated_pool = on_all_rows


def checked(run):
    """The run's arguments, after the checks every export of this stage makes."""
    if not warm.__file__.endswith("/stage246/warm.py"):
        raise SystemExit(f"warm is {warm.__file__}, not stage 246's copy")
    args = json.loads((Path(run) / "report.json").read_text())["args"]
    if args.get("backbone_scale", "None") not in (None, "None"):
        raise SystemExit("stage 246 scales no backbone")
    if args.get("train_rows", "None") != "None":
        raise SystemExit("stage 246's runs use no --train-rows")
    return args


def extra_codes(out, run, extra_dir):
    import code_audit
    import numpy as np

    checked(run)
    info = extra_of(run)
    device = warm.pick_device()
    report, model, pool, residual, step = code_audit.load_run(run, device, trained=True)
    if pool is None:
        raise SystemExit(f"{run.name}: the code must come from TailCode's head")
    a = report["args"]
    main_train = warm.Bank(a["bank"], "train", a["t1key"], None, residual, real=True)
    extra = warm.Bank(str(extra_dir), "train", a["t1key"], None, residual, real=True)
    if info is None:
        gauge, which = main_train, "the bank's training split"
    else:
        gauge = warm.JoinedBank(main_train, warm.Bank(info["dir"], "train", a["t1key"], None, residual, real=True))
        which = "all training rows"
    pool = warm.recalibrated_pool(model, pool, gauge, device)
    codes = {name: np.stack(warm.features(model, bank, device, pool=pool)["code"]).astype(np.float32)
             for name, bank in (("code_adni_train", main_train), ("code_extra", extra))}
    rows, digest, _ = extra246.bank_digest(extra_dir, a["t1key"])
    if codes["code_extra"].shape[1] != rows:
        raise SystemExit(f"{extra_dir}: {codes['code_extra'].shape[1]} codes for {rows} rows")
    meta = {"run": Path(run).name, "step": step, "extra_dir": str(extra_dir), "extra_rows": rows,
            "extra_sha256": digest, "gauge": which, "gauge_rows": len(gauge)}
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, **codes, meta=json.dumps(meta))
    print(f"EXTRA CODES {Path(out).name}: {codes['code_adni_train'].shape[1]} training rows of the bank and {rows} "
          f"extra rows, step {step}; gauge over {len(gauge)} rows ({which})", flush=True)


def main():
    if sys.argv[1] == "--extra-codes":
        extra_codes(Path(sys.argv[2]), Path(sys.argv[3]), Path(sys.argv[4]))
        return
    out, run = Path(sys.argv[1]), Path(sys.argv[2])
    args = checked(run)
    info = extra_of(run)
    if info is not None:
        patch(info, args["bank"], args["t1key"], args.get("residual") == "True")
    import adni_width  # imports warm (this copy) and code_audit

    adni_width.export(out, [run])


if __name__ == "__main__":
    main()
