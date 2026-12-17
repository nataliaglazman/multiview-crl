"""Stage 222's export (rules in causal/stage222/NOTES.md): stage90/adni_width.py's export, unchanged, for a run trained
with this stage's warm.py. code_audit.load_run builds the recipe's backbone and TailCode, which fits arm A. For arm E
(--backbone ae) the reload must build the autoencoder's encoders and FlatCode instead, so code_audit.load_run is
replaced by ``load``, which hands E's runs to warm.load_ae_run and every other run to the original.

  python export222.py OUT_DIR RUN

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
    if not warm.__file__.endswith("/stage222/warm.py"):
        raise SystemExit(f"warm is {warm.__file__}, not stage 222's copy")
    if code_audit.warm is not warm:
        raise SystemExit(f"code_audit imports {code_audit.warm.__file__}, not stage 222's copy")
    code_audit.load_run = load
    print("backbone", "ae (stage 157's encoder)" if is_ae(run) else "the recipe's", flush=True)
    import adni_width  # it calls code_audit.load_run at export time, so the replacement above is the one used

    adni_width.export(out, [run])


if __name__ == "__main__":
    main()
