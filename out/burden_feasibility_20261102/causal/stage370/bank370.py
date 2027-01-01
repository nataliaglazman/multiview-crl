"""Stage 370: stage 302's cut scans written again (its mask302.py, unchanged) into this stage's own folder, and compared with the checksums stage 302 kept."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "stage302"))
import mask302 as M

OLD = M.bank_dir("a", "cube")
M.bank_dir = lambda letter, region: M.D / "bank_causal_nofield_fixedpos_s370_cube"
problems = M.write("a", "cube")
new, old = (json.loads((p / "manifest.json").read_text())["files"] for p in (M.bank_dir("a", "cube"), OLD))
problems += [k for k in old if old[k]["sha256"] != new[k]["sha256"]]
print("BANK", "equals stage 302's, six files by checksum" if not problems else f"FAILS {problems}")
sys.exit(bool(problems))
