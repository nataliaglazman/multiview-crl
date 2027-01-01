"""Stage 494: saved group numbers for gate 1 -> known.json, before any number of this stage."""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
a, b = json.loads((HERE.parent / "stage489/back/answer.json").read_text())["versions"], json.loads((HERE.parent / "stage491/back/answer.json").read_text())["networks"]
out = {k: {"F1": a[v]["F1"][3], "whole": list(a[v]["whole"].values()), "own": list(a[v]["own part"].values())} for k, v in {"x0": "qx", "x1": "qx1", "x2": "qx2"}.items()}
out |= {k: {"F1": b[k]["F1"][3], "whole": list(b[k]["seven measures read"].values()), "own": list(b[k]["their own parts read"].values())} for k in "nsc"}
(HERE / "known.json").write_text(json.dumps(out, indent=1) + "\n")
print({k: [round(x, 4) for x in v["F1"]] for k, v in out.items()})
