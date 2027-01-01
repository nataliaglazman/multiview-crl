"""Stage 326: another gate for the scans at 10%, ONLY with the user's word (NOTES.md, 23 Dec: single regions show sulcal width too weakly there, all
16 together show it as well as the whole scan does). "Both are shown" then asks: the label reader finds each feature at .60 or more in all 16
regions together (sizing/union.json), and the spot at .60 or more in g01 and in g09 as before. "Same people" and "same scans" stay as gates326.py
measured them. The first gate's files are kept as gates_single_regions.*.

    python causal/stage326/gate_together326.py s326a10 "THE USER'S WORDS AND THE TIME"        (from the repository root; FOLDER=... for a test)"""

import json
import os
import shutil
import sys
from pathlib import Path

HERE = Path(os.environ.get("FOLDER", Path(__file__).resolve().parent))
TOGETHER, SPOT_READ = 0.60, 0.60


def main(tag, words):
    if len(words) < 20:
        raise SystemExit("the user's words and the time are needed")
    out = HERE / "gates" / tag
    if (out / "gates_single_regions.json").exists():
        raise SystemExit("this gate was already changed")
    row = json.loads((out / "gates.json").read_text())
    union = json.loads((HERE / "sizing" / "union.json").read_text())[f"bank_causal_nofield_fixedpos_{tag}"]["lower view"]
    spot = row["label_reader"]["spot"]
    shown = min(union["spot"], union["sulcal"]) >= TOGETHER and min(spot["g01"], spot["g09"]) >= SPOT_READ
    for name in ("gates.json", "gates.txt"):
        shutil.copy2(out / name, out / name.replace("gates", "gates_single_regions"))
    row.update({"both are shown": bool(shown), "changed": words, "regions together": union, "passes": bool(row["same people"] and row["same scans"] and shown)})
    word = lambda k: "passes" if row[k] else "FAILS"
    old = (out / "gates.txt").read_text().splitlines()
    lines = [f"Stage 326's scans, bank_causal_nofield_fixedpos_{tag}, read with the changed gate (all 16 regions together): {word('passes')}", *old[1:3],
             f"  both are shown: {word('both are shown')}: all 16 regions together: spot {union['spot']:.2f}, sulcal width {union['sulcal']:.2f} (bar {TOGETHER:g}); "
             f"spot g01 {spot['g01']:.2f}, g09 {spot['g09']:.2f} (bar {SPOT_READ:g})",
             f"  changed with the user's word: {words}", "  the first gate, on single regions (gates_single_regions.txt): " + old[3].strip()]
    (out / "gates.json").write_text(json.dumps(row, indent=1) + "\n")
    (out / "gates.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    return 0 if row["passes"] else 1


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:]))
