"""Stage 265's export (rules in causal/stage265/NOTES.md): stage 228's export228.py (e39d2e2c8bc3) with this stage's
warm.py, whose load_ae_run also rebuilds the split network of the --ae-tails and --predict-weight arms (MapCode,
MapTailCode). stage90/adni_width.py's export, unchanged: code_audit.load_run is replaced by ``load``, which hands a
--backbone ae run to warm.load_ae_run and any other run to the original; adni_width then recomputes the pool's gauge
over the clean training images (recalibrated_pool) for every arm.

  python export265.py OUT_DIR RUN

Run with this folder first on PYTHONPATH (warm is this stage's copy), then stage90 (adni_width) and the stage root.
"""

import json
import sys
from pathlib import Path

import code_audit
import warm

ORIGINAL_LOAD = code_audit.load_run


def is_ae(run):
    return json.loads((Path(run) / "report.json").read_text())["args"].get("backbone", "recipe") == "ae"


def load(run, device, trained=True):
    """code_audit.load_run, or warm.load_ae_run for a --backbone ae run."""
    return warm.load_ae_run(run, device, trained) if is_ae(run) else ORIGINAL_LOAD(Path(run), device, trained)


def main():
    out, run = Path(sys.argv[1]), Path(sys.argv[2])
    if not warm.__file__.endswith("/stage265/warm.py"):
        raise SystemExit(f"warm is {warm.__file__}, not stage 265's copy")
    if code_audit.warm is not warm:
        raise SystemExit(f"code_audit imports {code_audit.warm.__file__}, not stage 265's copy")
    code_audit.load_run = load
    print("backbone", "ae (stage 157's encoder)" if is_ae(run) else "the recipe's", flush=True)
    import adni_width  # it calls code_audit.load_run at export time, so the replacement above is the one used

    adni_width.export(out, [run])


if __name__ == "__main__":
    main()
