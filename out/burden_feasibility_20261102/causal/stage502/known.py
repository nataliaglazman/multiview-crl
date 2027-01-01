"""Numbers that the gates must repeat, from stage 495's group results. -> known.json"""
import json
from pathlib import Path

H = Path(__file__).resolve().parent
a = json.loads((H.parent / "stage495/back/answer.json").read_text())
v = a["versions"]
out = {q: {"F1": v[q]["F1"][3], "agreement": v[q]["agreement"], "253 measures": v[q]["253 measures"]} for q in ("k", "m", "c", "n", "s")} | {"measured values": a["checks"]["measured values"]}
(H / "known.json").write_text(json.dumps(out, indent=1))
print(json.dumps(out)[:300])
