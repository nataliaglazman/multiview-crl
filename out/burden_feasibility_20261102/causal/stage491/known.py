"""Stage 491: saved group numbers for gate 1 -> known.json, before any number of this stage."""
import json
from pathlib import Path

HERE, C = Path(__file__).resolve().parent, Path("/home/ng24/projects/multiview-crl/out/burden_feasibility_20261102/causal")
r = json.loads((HERE.parent / "stage488/back/result.json").read_text())["graph"]["sets"]
v = json.loads((HERE.parent / "stage489/back/answer.json").read_text())["versions"]
q = json.loads((C / "stage487/back/answer.json").read_text())["values"]
F1 = {"s": r["new network, its answers"]["side"]["seeds"][:1], "n": r["new network, its code"]["side"]["seeds"][:1], "g": r["contrastive + agnostic fine detail"]["side"]["seeds"][:1],
      "c": r["contrastive"]["side"]["seeds"], "e": r["autoencoder"]["side"]["seeds"], "q": r["contrastive + fine detail"]["side"]["seeds"], "f": v["qx1"]["F1"][3]}
one = {"s": r["new network, its answers"]["one"]["seeds"][:1], "n": r["new network, its code"]["one"]["seeds"][:1], "c": r["contrastive"]["one"]["seeds"], "e": r["autoencoder"]["one"]["seeds"], "f": v["qx1"]["one scan"][3]}
# stage 487's names: said = the answers, new = the new network's code, plain = the usual contrastive network, detail = LD
codes = {k: {"agreement": [q[f"{s}|{n}|0"]["agree"] for s in (42, 1, 2)], "253 measures": [q[f"{s}|{n}|0"]["read"] for s in (42, 1, 2)]} for k, n in {"s": "said", "n": "new", "c": "plain", "q": "detail"}.items()}
(HERE / "known.json").write_text(json.dumps({"F1": F1, "one scan": one, "codes": codes, "measured values": json.loads((HERE.parent / "stage489/known.json").read_text())["measured values"][0]}, indent=1) + "\n")
