"""Stage 296's masked bank (rules: causal/stage296/NOTES.md): stage 283's bank L with every scan set to zero outside
one of stage 151's geometric parcels. Stage 293's mask293.py does the work, unchanged (its checksum is checked);
only its source bank and the name of the copy are set here. The latents, the lesion cells and the causal graph are
links to bank L's files; the residuals and bases are left out. Gate M is mask293.py's own check. Run from the repo
root.

    python out/burden_feasibility_20261102/causal/stage296/mask296.py write g09
    python out/burden_feasibility_20261102/causal/stage296/mask296.py check g09      # gate M again
"""

import hashlib
import importlib.util
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
MASK293 = HERE.parent / "stage293" / "mask293.py"
MASK293_SHA = "72cc9b5a460f"
SOURCE = "bank_causal_nofield_fixedpos_s283l"


def load():
    got = hashlib.sha256(MASK293.read_bytes()).hexdigest()[:12]
    if got != MASK293_SHA:
        raise SystemExit(f"stage 293's mask293.py is {got}, not {MASK293_SHA}")
    spec = importlib.util.spec_from_file_location("mask293", MASK293)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.SOURCE = module.D / SOURCE
    module.bank_dir = lambda parcel: module.D / f"{SOURCE}_{parcel}"
    return module


if __name__ == "__main__":
    M = load()
    if not (M.SOURCE / "bank283.json").exists():
        raise SystemExit(f"{M.SOURCE} is not stage 283's bank")
    sys.exit(M.main())
