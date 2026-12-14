"""Stage 157 step 3's smoke measurement: runs warm157.py (beside this folder's parent, as on the cluster, or --warm)
with the given arguments, then writes the card, its memory, torch's peak allocated and reserved memory and the wall
time to OUT.json. Nothing in the run changes.

    python smoke.py OUT.json [--warm PATH] -- BANK RUN cold STEPS EVERY [warm157.py's options]
"""

import json
import runpy
import sys
import time
from pathlib import Path

import torch


def main():
    argv = sys.argv[1:]
    if "--" not in argv:
        sys.exit(__doc__)
    split = argv.index("--")
    own, rest = argv[:split], argv[split + 1 :]
    out = Path(own[0])
    warm = Path(own[own.index("--warm") + 1]) if "--warm" in own else Path(__file__).resolve().parents[1] / "warm157.py"
    sys.argv = [str(warm)] + rest
    start = time.time()
    try:
        runpy.run_path(str(warm), run_name="__main__")
    except SystemExit as stop:
        if stop.code not in (None, 0):
            raise
    row = {"wall_s": round(time.time() - start, 1), "args": rest}
    if torch.cuda.is_available():
        card = torch.cuda.get_device_properties(0)
        row.update(
            card=card.name,
            total_gib=round(card.total_memory / 2**30, 2),
            peak_allocated_gib=round(torch.cuda.max_memory_allocated() / 2**30, 2),
            peak_reserved_gib=round(torch.cuda.max_memory_reserved() / 2**30, 2),
        )
    out.write_text(json.dumps(row, indent=1) + "\n")
    print("SMOKE", json.dumps({k: v for k, v in row.items() if k != "args"}), flush=True)


if __name__ == "__main__":
    main()
