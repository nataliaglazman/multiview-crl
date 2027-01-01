"""Stage 352 (rules: NOTES.md): the cube scans of stage 302, deleted on 23 Dec, written again by stage 302's own mask302.py into a folder of this stage.
All six files must have the checksums that the old folder's manifest.json holds. Run from the repo root.

    python out/burden_feasibility_20261102/causal/stage352/cube352.py write | check
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "stage302"))
import mask302 as M  # noqa: E402

OLD = M.bank_dir("a", "cube")
NEW = OLD.with_name(OLD.name + "_s352")
M.bank_dir = lambda letter, region: NEW


def main():
    if sys.argv[1] == "write":
        M.write("a", "cube")
    problems = M.check("a", "cube", deep=True)
    old, new = (json.loads((d / "manifest.json").read_text()) for d in (OLD, NEW))
    differ = [k for k, v in old["files"].items() if M.sha256(NEW / k) != v["sha256"] or new["files"][k] != v]
    same = not problems and not differ and len(old["files"]) == 6 and old["box"] == new["box"] and old["linked"] == new["linked"]
    print(f"CUBE {'MATCHES' if same else 'DIFFERS'}: {6 - len(differ)} of 6 files have the checksums saved on 22 Dec" + (f"; differ: {differ}" if differ else ""), flush=True)
    sys.exit(not same)


if __name__ == "__main__":
    main()
