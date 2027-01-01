"""Stage 495: saved group numbers -> known.json, before any number of this stage."""
import json
from pathlib import Path

HERE, C = Path(__file__).resolve().parent, Path("/home/ng24/projects/multiview-crl/out/burden_feasibility_20261102/causal")
a = json.loads((HERE.parent / "stage491/back/answer.json").read_text())
e = json.loads((C / "stage493/back/check.json").read_text())["values"]["E|0"]
three = {v: a["networks"][v] for v in "snc"}
(HERE / "known.json").write_text(json.dumps({"F1": {v: r["F1"][3] for v, r in three.items()}, "one scan": {v: r["one scan"][3] for v, r in three.items()},
                                             "codes": {v: {k: r[k] for k in ("agreement", "253 measures")} for v, r in three.items()}, "measured values": a["checks"]["measured values"],
                                             "exact formula": {"agreement": e["agree"], "253 measures": e["read"]}}, indent=1))
