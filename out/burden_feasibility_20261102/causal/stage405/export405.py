"""Stage 405's copy of stage 276's export276.py (1e1537ea7743), written by make_warm405.py: it must be run from this folder so that warm is stage 405's copy,
whose load_ae_run also builds the finer last layer when the run's report says --fine-last.

Stage 276's export (rules in causal/stage276/NOTES.md): stage 228's export228.py (e39d2e2c8bc3) with this stage's
warm.py, whose load_ae_run builds the fifth convolution when the run's report says --fifth-conv. stage90/adni_width.py's
export, unchanged; every stage 276 arm is a --backbone ae run, so code_audit.load_run is replaced by ``load``.
  python export276.py OUT_DIR RUN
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
    if not warm.__file__.endswith("/stage405/warm.py"):
        raise SystemExit(f"warm is {warm.__file__}, not stage 405's copy")
    if code_audit.warm is not warm:
        raise SystemExit(f"code_audit imports {code_audit.warm.__file__}, not stage 405's copy")
    code_audit.load_run = load
    args = json.loads((run / "report.json").read_text())["args"]
    print("backbone", "ae (stage 157's encoder)" if is_ae(run) else "the recipe's",
          "with the fifth convolution" if args.get("fifth_conv") == "True" else "", "as the finer last layer" if args.get("fine_last") == "True" else "", flush=True)
    import adni_width  # it calls code_audit.load_run at export time, so the replacement above is the one used

    adni_width.export(out, [run])


if __name__ == "__main__":
    main()
