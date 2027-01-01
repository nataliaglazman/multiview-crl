"""Stage 496: saved group numbers -> known.json, before any number of this stage. Copies in the order 42, 1, 2; a shorter list holds copy 42 only."""
import json
from pathlib import Path

HERE, C = Path(__file__).resolve().parent, Path("/home/ng24/projects/multiview-crl/out/burden_feasibility_20261102/causal")
v = json.loads((C / "stage493/back/check.json").read_text())["values"]
q = json.loads(next((C / "stage384").rglob("result2.json")).read_text())["codes"]["S; both scans"]["253, families alike"]
g = json.loads((C / "stage433/back/result.json").read_text())["graph"]["sets"]["1 mm contrastive"]["side"]["seeds"]
one, two = {"u": "plain1|0", "D": "D|0", "B": "A|0", "E": "E|0"}, json.loads((HERE.parent / "stage495/known.json").read_text())   # the 2 mm codes of the networks: stage 491's numbers, made on the lab PC
(HERE / "known.json").write_text(json.dumps({"253 measures": {"P": [q]} | {k: [v[n]["read"]] for k, n in one.items()} | {k: two["codes"][k]["253 measures"] for k in "nsc"}, "agreement": {k: [v[n]["agree"]] for k, n in one.items()} | {k: two["codes"][k]["agreement"] for k in "nsc"}, "F1": {"u": g} | {k: two["F1"][k] for k in "nsc"},
                                             "measured values": two["measured values"]}, indent=1))
print((HERE / "known.json").read_text())
