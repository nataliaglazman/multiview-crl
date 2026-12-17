"""Stage 251's export of a --backbone ae run's untrained twin (rules in causal/stage251/NOTES.md): stage90/adni_width.py's
export, unchanged, with code_audit.load_run replaced by stage 228's export228.load(run, device, trained=False), so the
encoders are warm.load_ae_run's at the run's seed (the weights E512 and P512 both start from). RUN is a folder holding
the run's report.json; the export is OUT_DIR/RUN.npz.

  python export_twin251.py OUT_DIR RUN

Run with stage 228's folder first on PYTHONPATH (warm and export228 are stage 228's), then stage90 (adni_width) and the
stage root.
"""

import sys
from pathlib import Path

import code_audit
import export228
import warm


def main():
    out, run = Path(sys.argv[1]), Path(sys.argv[2])
    if not warm.__file__.endswith("/stage228/warm.py"):
        raise SystemExit(f"warm is {warm.__file__}, not stage 228's copy")
    if code_audit.warm is not warm or export228.warm is not warm:
        raise SystemExit("code_audit or export228 imports another warm.py")
    if not export228.is_ae(run):
        raise SystemExit(f"{run}: not a --backbone ae run")
    if (out / f"{run.name}.npz").exists():
        raise SystemExit(f"{out / run.name}.npz exists: remove it first (adni_width would compare it with a model.pt)")
    code_audit.load_run = lambda r, device, trained=True: export228.load(r, device, trained=False)
    print("untrained twin of", run.name, flush=True)
    import adni_width  # it calls code_audit.load_run at export time, so the replacement above is the one used

    adni_width.export(out, [run])


if __name__ == "__main__":
    main()
