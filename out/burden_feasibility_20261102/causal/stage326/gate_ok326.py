"""Stage 326: do the scans' gates allow this part of the test? Prints why and ends with 0 (yes) or 1 (no).

    python causal/stage326/gate_ok326.py s326a40 first|rest        (FOLDER=...: only for tests)

The whole gate passes: yes. Otherwise only the first part (the spot alone, g01 and g09) may run, on the parts of the gate that cover the spot (same
people, same scans, the spot shown in both regions), and only with the user's words in gates/TAG/word.txt (NOTES.md, 23 Dec 17:12 and 20:28)."""

import json
import os
import sys
from pathlib import Path

HERE = Path(os.environ.get("FOLDER", Path(__file__).resolve().parent))


def main(tag, part):
    folder = HERE / "gates" / tag
    gate = json.loads((folder / "gates.json").read_text())
    if gate["passes"] and (folder / "gates.txt").read_text().splitlines()[0].endswith("passes"):
        return True, "the scans' gate passes" + (f" (changed with the user's word: {gate['changed']})" if "changed" in gate else "")
    spot = gate["label_reader"]["spot"]
    if part != "first" or not (gate["same people"] and gate["same scans"] and min(spot["g01"], spot["g09"]) >= 0.60):
        return False, "the scans' gate has not passed"
    word = (folder / "word.txt").read_text().strip() if (folder / "word.txt").exists() else ""
    if len(word) < 20:
        return False, "the gate passes for the spot only, and the user's word is not on file"
    return True, f"the gate passes for the spot (g01 {spot['g01']:.2f}, g09 {spot['g09']:.2f}); the user: {word}"


if __name__ == "__main__":
    ok, why = main(*sys.argv[1:])
    print(why)
    sys.exit(0 if ok else 1)
