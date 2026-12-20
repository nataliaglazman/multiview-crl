"""Stage 273's export (rules in causal/stage273/NOTES.md): stage 228's export228.py (e39d2e2c8bc3) with this stage's
warm.py, whose load_ae_run also rebuilds a --hybrid run (C's backbone, its map averaged to 6^3, flatten, one linear map)
and loads every weight strictly. Any other --backbone ae run loads as stage 228's does; stage90/adni_width.py's export,
unchanged.

  python export273.py OUT_DIR RUN

Run with this folder first on PYTHONPATH (warm is this stage's copy), then stage90 (adni_width) and the stage root.
"""

import json
import sys
from pathlib import Path

import code_audit
import warm

ORIGINAL_LOAD = code_audit.load_run


def run_args(run):
    return json.loads((Path(run) / "report.json").read_text())["args"]


def is_ae(run):
    return run_args(run).get("backbone", "recipe") == "ae"


def load(run, device, trained=True):
    """code_audit.load_run, or warm.load_ae_run for a --backbone ae run (a --hybrid run included)."""
    return warm.load_ae_run(run, device, trained) if is_ae(run) else ORIGINAL_LOAD(Path(run), device, trained)


def main():
    out, run = Path(sys.argv[1]), Path(sys.argv[2])
    if not warm.__file__.endswith("/stage273/warm.py"):
        raise SystemExit(f"warm is {warm.__file__}, not stage 273's copy")
    if code_audit.warm is not warm:
        raise SystemExit(f"code_audit imports {code_audit.warm.__file__}, not stage 273's copy")
    code_audit.load_run = load
    if run_args(run).get("hybrid") == "True":
        kind = "C's map averaged to 6^3, flatten, one linear map (stage 273 H)"
    else:
        kind = "ae (stage 157's encoder)" if is_ae(run) else "the recipe's"
    print("backbone", kind, flush=True)
    import adni_width  # it calls code_audit.load_run at export time, so the replacement above is the one used

    adni_width.export(out, [run])


if __name__ == "__main__":
    main()
