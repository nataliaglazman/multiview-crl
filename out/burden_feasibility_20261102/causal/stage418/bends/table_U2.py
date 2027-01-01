"""Parts U2/U3: the table for the paper, from saved estimates (no new run) -> U2_table.txt, U2_table.csv"""
import csv, json
import numpy as np
import result_U2 as R
KIND = {"alike": "look-alikes", "random": "random partner", "none": "match alone, as drawn", "detail": "31a, as drawn", "contrastive128": "look-alikes", "auto alike": "autoencoder, turned up, look-alikes", "auto random": "autoencoder, turned up, random",
        "auto drawn": "autoencoder, as drawn, look-alikes", "auto128 alike": "autoencoder, turned up, look-alikes"}
def name(n):
    if n.startswith("loudest"):
        _, k, q = n.split(); return "loudest patterns, " + ("as drawn" if q == "drawn" else "turned up"), k, "-"
    if n.startswith("match"): return "straight-line match", n.split()[1], "-"
    if n in ("nothing", "true eight", "true seven"): return {"nothing": "nothing adjusted", "true eight": "true factors", "true seven": "true factors without the spot"}[n], "-", "-"
    a, s = n.rsplit(" ", 1); return KIND[a], "128" if "128" in a else "512", s
order = [f"{k} {s}" for k in ("alike", "contrastive128", "random", "none", "detail") for s in (6, 7, 8) if f"{k} {s}|T1" in R.A] + ["auto alike 6", "auto random 6", "auto drawn 6", "auto128 alike 6"] + [f"loudest {k} {q}" for k in (512, 128) for q in ("drawn", "up")] + ["match 512", "match 128", "true eight", "true seven", "nothing"]
rows, out = [], ["kind | numbers | copy | scan | usual: total, missed spot | gentler: total, missed spot | R2 of the spot"]
for n in order:
    for t in (("-",) if f"{n}|-" in R.A else R.SCANS):
        x = R.A[f"{n}|{t}"].mean(0); r = R.R2.get(f"{n}|{t}")
        rows.append([*name(n), t, *(round(float(q), 4) for q in (x[0], x[0] - x[1], x[2], x[2] - x[3])), "" if r is None else round(r, 3)])
        k = rows[-1]; out.append(f"{k[0]} | {k[1]} | {k[2]} | {t} | {k[4]:+.3f}, {k[5]:+.3f} | {k[6]:+.3f}, {k[7]:+.3f} | {'-' if r is None else f'{r:.2f}'}")
g = json.loads((R.S / "U2_graph1.json").read_text())
out += ["", "graphs (20 each): kind | numbers | copy | true links | wrong at the spot | wrong elsewhere | F1"]
for n in [*order[:-3], "true factors"]:
    q = [e for e in g if e["net"] == n]; m = [np.mean([e[k] for e in q]) for k in ("true links", "wrong at the spot", "wrong elsewhere", "f1")]
    out.append(" | ".join(name(n) if n != "true factors" else (n, "-", "-")) + " | " + " | ".join(f"{e:.2f}" for e in m) + f" ({len(q)})" * (len(q) != 20))
out += ["", "u8: 31a minus match alone, gentler adjustment, total bias (copy 8 against the mean of copies 6 and 7)"]
for s in R.SEEDS:
    p = lambda t: np.mean([R.total(f"none {q}", t, "gentler") for q in ((6, 7) if s == 8 else (s,))], 0)
    d = {t: R.total(f"detail {s}", t, "gentler") - p(t) for t in R.SCANS}
    out.append(f"copy {s}: T1 {R.show(R.f3(d['T1']))}; FLAIR {R.show(R.f3(d['FLAIR']))}; mean {R.show(R.f3((d['T1'] + d['FLAIR']) / 2))}")
(R.S / "U2_table.txt").write_text("\n".join(out) + "\n"); print("\n".join(out))
with open(R.S / "U2_table.csv", "w") as f: csv.writer(f).writerows([["kind", "numbers", "copy", "scan", "usual total", "usual missed spot", "gentler total", "gentler missed spot", "R2 spot"], *rows])
