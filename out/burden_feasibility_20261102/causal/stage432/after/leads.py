"""The two figure tables of stages 431 and 432 from their group results; no person's value is read.   python leads.py [431] [432]"""
import csv
import json
import sys
from pathlib import Path

C = Path(__file__).resolve().parents[2]
FULL = {"contrastive": "contrastive", "autoencoder": "autoencoder", "paired autoencoder": "paired autoencoder", "untrained": "untrained"}


def table(stage, out, places, kinds, first, names=None):
    rows = list(csv.DictReader(open(C / f"stage{stage}/back/measures.csv", encoding="utf-8")))
    with open(C / f"stage{stage}/back/{out}", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["place", *(["measure"] if names is None else ["measure", "FreeSurfer name"]), "kind", *kinds])
        for place, head in places.items():
            for r in rows:
                n = r[first]
                more = [n, r["kind"]] if names is None else [n, names[n]["what"], names[n]["family"]]
                w.writerow([place, *more, *(r[f"{head} {k}"] for k in kinds)])
    print(out, len(rows), "measures")


if "431" in sys.argv:
    table(431, "lead-amigo.csv", {"amigo_code": "code", "amigo_inside": "inside"}, ["contrastive", "autoencoder", "untrained"], "GIF volume")
if "432" in sys.argv:
    names = {m["name"]: m for m in json.loads((C / "stage371/measures371.json").read_text())["measures"]}
    table(432, "lead-paired-ae.csv", {"inside_2mm": "inside", "code_2mm": "code"}, ["contrastive", "autoencoder", "paired autoencoder", "untrained"], "ADNI name", names)
