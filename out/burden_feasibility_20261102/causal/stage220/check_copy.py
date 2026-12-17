"""Stage 220's build check (rules in causal/stage220/NOTES.md), on the PC, CPU only, on a synthetic stand-in bank (no
ADNI data). Stage 205's check_copy.py, adapted to this stage's one change (--recon-target).
  - Flags off: the cluster's warm.py (69506dc92387) and this copy run the recipe's flags for a few steps from the same
    seed and must leave the same model, TailCode, prediction maps and report (arm CV runs this way).
  - R unchanged: stage 205's copy (74ad37258a12) with --recon-weight auto, and this copy with --recon-weight auto, alone
    and with --recon-target same, must leave the same model, prediction maps, reconstruction decoders and weight.
  - X (--recon-weight auto --recon-target other) must train, leave a model different from R's, log its weight and the
    other-view target, save its decoders, and reload for export (export220 and code_audit.load_run with this copy
    imported as warm, giving finite 20-unit codes).
  - --recon-target other without --recon-weight must be refused.

  python check_copy.py ORIGINAL_WARM SOURCE_BANK WORKDIR [--steps 6]

Run from the repo root with PYTHONPATH=out/burden_feasibility_20261102:out/regional_pilot_20261028/shim:.
"""

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
STAGE205 = HERE.parent / "stage205"
sys.path.insert(0, str(STAGE205))
import check_copy as C205  # noqa: E402  (stage 205's stand_in, train, largest_gap and sha, unchanged)

sys.path.remove(str(STAGE205))
ROOT = HERE.parents[1]  # out/burden_feasibility_20261102
ORIGINAL = "69506dc92387"
COPY205 = "74ad37258a12"
R = ["--recon-weight", "auto"]
X = ["--recon-weight", "auto", "--recon-target", "other"]


def recon_gap(a, b):
    """The largest difference between two runs' reconstruction decoders and weights (inf if either lacks them)."""
    sa, sb = torch.load(a / "model.pt", map_location="cpu"), torch.load(b / "model.pt", map_location="cpu")
    if "recon" not in sa or "recon" not in sb:
        return float("inf")
    da, db = sa["recon"]["decoders"], sb["recon"]["decoders"]
    if set(da) != set(db):
        return float("inf")
    worst = abs(float(sa["recon"]["weight"]) - float(sb["recon"]["weight"]))
    for k in da:
        if da[k].shape != db[k].shape:
            return float("inf")
        if not torch.equal(da[k], db[k]):
            worst = max(worst, float((da[k].double() - db[k].double()).abs().max()))
    return worst


def main():
    p = argparse.ArgumentParser()
    p.add_argument("original", type=Path)
    p.add_argument("source", type=Path)
    p.add_argument("work", type=Path)
    p.add_argument("--steps", type=int, default=6)
    a = p.parse_args()
    if C205.sha(a.original) != ORIGINAL:
        raise SystemExit(f"{a.original} is not the cluster's warm.py {ORIGINAL}")
    copy, copy205 = HERE / "warm.py", STAGE205 / "warm.py"
    if C205.sha(copy205) != COPY205:
        raise SystemExit(f"stage205/warm.py is not {COPY205}")
    if a.work.exists():
        shutil.rmtree(a.work)
    bank = C205.stand_in(a.source, a.work / "bank")
    orig_dir = a.work / "original"  # the original reads reference/flags.txt beside itself
    (orig_dir / "reference").mkdir(parents=True)
    shutil.copy(a.original, orig_dir / "warm.py")
    shutil.copy(ROOT / "reference" / "flags.txt", orig_dir / "reference" / "flags.txt")
    print("copy", C205.sha(copy), "original", C205.sha(orig_dir / "warm.py"), "stage 205's copy", C205.sha(copy205),
          flush=True)

    def history(run):
        return json.dumps(json.loads((a.work / run / "report.json").read_text())["history"], sort_keys=True)

    refused = subprocess.run([sys.executable, str(copy), str(bank), str(a.work / "run_refused"), "cold", "2", "1",
                              "--recon-target", "other"], capture_output=True, text=True)
    ok = refused.returncode != 0 and "--recon-target needs --recon-weight" in refused.stderr
    print(f"--recon-target other alone refused: {ok}", flush=True)

    C205.train(orig_dir / "warm.py", bank, a.work / "run_original", a.steps)
    C205.train(copy, bank, a.work / "run_copy", a.steps)
    worst = C205.largest_gap(a.work / "run_original", a.work / "run_copy")
    same = history("run_original") == history("run_copy")
    ok &= worst == 0.0 and same
    print(f"flags off: largest difference {worst:.3g}; reports {'equal' if same else 'DIFFER'}", flush=True)

    C205.train(copy205, bank, a.work / "run_R205", a.steps, R)
    for name, extra in (("R", R), ("R same", R + ["--recon-target", "same"])):
        run = "run_" + name.replace(" ", "_")
        C205.train(copy, bank, a.work / run, a.steps, extra)
        gap = C205.largest_gap(a.work / "run_R205", a.work / run)
        rgap = recon_gap(a.work / "run_R205", a.work / run)
        same = history("run_R205") == history(run)
        ok &= gap == 0.0 and rgap == 0.0 and same
        print(f"{name} ({' '.join(extra)}) against stage 205's copy: largest difference {gap:.3g}, decoders and weight "
              f"{rgap:.3g}; reports {'equal' if same else 'DIFFER'}", flush=True)

    sys.path.insert(0, str(HERE))
    import export220  # imports warm: this copy, first on the path, as in the export job
    import code_audit

    assert Path(code_audit.warm.__file__).resolve() == copy.resolve(), code_audit.warm.__file__
    log = C205.train(copy, bank, a.work / "run_X", a.steps, X)
    gap_r = C205.largest_gap(a.work / "run_R205", a.work / "run_X")
    state = torch.load(a.work / "run_X" / "model.pt", map_location="cpu")
    logged = ("reconstruction weight set at step 1" in log and "rebuilds the other view's clean scan" in log
              and "recon" in state and state["recon"]["weight"] > 0)
    assert export220.scale_of(a.work / "run_X") is None
    _, model, pool, _, step = code_audit.load_run(a.work / "run_X", "cpu")
    bank_t = code_audit.warm.Bank(str(bank), "val", "t1_04", 8, True, real=True)
    codes = code_audit.warm.features(model, bank_t, "cpu", pool=pool)["code"]
    loads = step == a.steps and all(np.isfinite(c).all() and c.shape == (8, 20) for c in codes)
    trains = gap_r > 0
    ok &= trains and logged and loads
    print(f"arm X {' '.join(X)}: differs from R (difference {gap_r:.3g}) {trains}; weight and other-view target logged, "
          f"decoders saved {logged}; reloads for export {loads}", flush=True)
    print("CHECK COPY", "PASSES" if ok else "FAILS", flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
