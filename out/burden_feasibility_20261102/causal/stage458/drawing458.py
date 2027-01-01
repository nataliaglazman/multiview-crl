"""Stage 458: people needed, and the drawing list, from back/*.json. Never re-scores. A link is the mean over copies of its share of repeats."""
import json
from itertools import combinations
from pathlib import Path

B = Path(__file__).parent / "back"
size, real, known = (json.loads((B / f"{f}.json").read_text()) for f in ("size", "real", "known"))
groups = [(a, m) for a in ("regions", "whole brain", "tuned, 2 mm") for m in ("contrastive", "autoencoder", "untrained")]
mean = lambda x: sum(x) / len(x)  # noqa: E731
q = size["share of draws with the link, by copy"]
for y in ("age", "sex"):
    for way in ("few patterns", "best test"):
        for a, m in groups:
            v = [x[f"{way}|{y}"] for k, x in q.items() if k.startswith(f"{a}|{m}|")]
            print(y, way, a, m, "|", "  ".join(f"{n}: one {50 * mean([c[n]['T1'] + c[n]['FLAIR'] for c in v]):.0f} (T1 {100 * mean([c[n]['T1'] for c in v]):.0f}, FLAIR {100 * mean([c[n]['FLAIR'] for c in v]):.0f}) both {100 * mean([c[n]['both'] for c in v]):.0f}" for n in v[0]))
draw = {}
for g, x in real.items():
    names, pairs = x["nodes"], list(combinations(x["nodes"], 2))
    for a, m in groups:
        v = [n for k, n in x["networks"].items() if k.startswith(f"{a}|{m}|")]
        if not v:
            continue
        views = {"one scan": [c[w] for c in v for w in ("T1", "FLAIR")], "T1": [c["T1"] for c in v], "FLAIR": [c["FLAIR"] for c in v], "both scans": [c["both"] for c in v]}
        for w, cs in views.items():
            share = [mean([c["share of repeats, %"][i] for c in cs]) for i in range(len(pairs))]
            row = [[*p, round(s)] for p, s in zip(pairs, share) if not {*p} <= {"age", "sex", "APOE4"} and (s >= 50 or p[0] == "brain")]
            draw.setdefault(g, {}).setdefault(f"{a}|{m}", {})[w] = row
            whole = {k: "/".join(str(round(100 * mean([c[k][i] for c in cs]))) for i in range(len(names) - 1)) for k in ("whole code linked, beside the covariates", "and beside all other nodes")}
            if w in ("one scan", "both scans"):
                print(g, "|", a, m, w, "| brain-" + "/".join(names[1:]), "/".join(str(r[2]) for r in row if r[0] == "brain"), "| whole code:", *whole.values())
(B / "drawing.json").write_text(json.dumps(draw))
for m in ("contrastive", "autoencoder"):
    print(m, json.dumps({w: draw["unseen, site and settings"][f"regions|{m}"][w] for w in ("one scan", "both scans")}))
s = known["markers that only the scanner moves (T1, FLAIR, both; best test)"]
print("scanner-only markers, scanner in, one scan / both:", {k: f"{50 * (v['scanner in'][0] + v['scanner in'][1]):.0f}/{100 * v['scanner in'][2]:.0f}" for k, v in s.items()})
