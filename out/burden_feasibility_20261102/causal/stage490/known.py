"""Stage 490: the saved group numbers that gate 1 compares with -> known.json. Written and run before any number of this stage."""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
C = Path("/home/ng24/projects/multiview-crl/out/burden_feasibility_20261102/causal")
read = lambda f: json.loads(f.read_text())
a, v = read(C / "stage478/results/answer.json"), read(C / "stage476/back/netrule.json")["values"]
out = {k: {"agreement": a[f"{k}|"]["agreement"][3], "both": a[f"{k}|"]["side"][3], "T1": a[f"{k}|"]["T1"][3], "FLAIR": a[f"{k}|"]["FLAIR"][3]} for k in ("one", "detail")}
new = read(C / "stage481/back/net.json")["values"]["new|0"]
out["agnostic"] = {"agreement": [v["new"]["agree"]], "both": [v["new"]["read"]], "T1": [v["new"]["T1"]], "FLAIR": [v["new"]["FLAIR"]]}
out["aligned"] = {"agreement": [new["agree"]], "both": [new["read"]], "T1": [new["T1"]], "FLAIR": [new["FLAIR"]]}
for k, n in (("one", v["plain"]), ("detail", v["detail"]), ("agnostic", v["new"]), ("aligned", new)):
    out[k]["own, seed 42"] = n["own"]
g, h = read(HERE.parent / "stage489/known.json")["graph"], read(HERE.parent / "stage488/back/result.json")["graph"]["sets"]
for k, x in (("one", g["c"]["side"]["seeds"]), ("detail", g["q"]["side"]["seeds"]), ("agnostic", h["contrastive + agnostic fine detail"]["side"]["F1"][:1]), ("aligned", h["new network, its code"]["side"]["F1"][:1])):
    out[k]["F1"] = x
(HERE / "known.json").write_text(json.dumps(out, indent=1) + "\n")
print(json.dumps(out))
