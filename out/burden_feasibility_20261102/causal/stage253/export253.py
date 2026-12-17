"""Stage 253's export (rules in causal/stage253/NOTES.md): stage 220's export220.py with stage 253's copy of warm.py
(stage90/adni_width.py's export, unchanged: the gauge recomputed over all training subjects, as for CV). Stage 253
scales no backbone, so the patch below never runs; it is kept so the file differs from stage 220's only in the copy it
checks for.

  python export253.py OUT_DIR RUN

Run with this folder first on PYTHONPATH (warm is this stage's copy), then stage90 (adni_width) and the stage root.
"""

import json
import sys
from pathlib import Path

import warm


def scale_of(run):
    value = json.loads((Path(run) / "report.json").read_text())["args"].get("backbone_scale", "None")
    return None if value in (None, "None") else float(value)


def patch(scale):
    """warm.run_args() and TailCode's default channels for a backbone scaled by ``scale``."""
    original = warm.run_args

    def scaled():
        args = original()
        args.hidden_channels = int(round(args.hidden_channels * scale))
        args.res_channels = int(round(args.res_channels * scale))
        return args

    warm.run_args = scaled
    warm.TAIL_CHANNELS = int(round(original().hidden_channels * scale))


def main():
    out, run = Path(sys.argv[1]), Path(sys.argv[2])
    if not warm.__file__.endswith("/stage253/warm.py"):
        raise SystemExit(f"warm is {warm.__file__}, not stage 253's copy")
    scale = scale_of(run)
    if scale is not None:
        patch(scale)
        print("backbone scale", scale, "hidden channels", warm.run_args().hidden_channels, flush=True)
    import adni_width  # after the patch; it imports warm and code_audit, which call warm.run_args at load time

    adni_width.export(out, [run])


if __name__ == "__main__":
    main()
