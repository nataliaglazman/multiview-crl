# Is "fainter features are read less" more than noisier labels, and does it hold inside a type of feature? Group results only: one number a feature.
import json, math, random
d = json.load(open("out314/result.json")); t = json.load(open("s312/types.json")); rep = json.load(open("repeat.json")); n = d["names"]; s = d["strength"]; kind = {x: g for g, v in t.items() for x in v}
top = [max(a, b) for a, b in zip(s["T1"]["own"], s["FLAIR"]["own"])]; whole = d["leads"]["512"]["whole"]; own = d["leads"]["512"]["own"]; R = [rep[x] for x in n]
def rank(v): o = sorted(range(len(v)), key=v.__getitem__); r = [0.0] * len(v); [r.__setitem__(j, i) for i, j in enumerate(o)]; return r
def pear(x, y): mx, my = sum(x) / len(x), sum(y) / len(y); return sum((a - mx) * (b - my) for a, b in zip(x, y)) / math.sqrt(sum((a - mx) ** 2 for a in x) * sum((b - my) ** 2 for b in y))
def rc(x, y): return pear(rank(x), rank(y))
def part(x, y, z): a, b, c = rc(x, y), rc(x, z), rc(y, z); return (a - b * c) / math.sqrt((1 - b * b) * (1 - c * c))
def ci(x, y, k=2000):
    r = random.Random(1); v = sorted(rc([x[i] for i in q], [y[i] for i in q]) for q in ([r.randrange(len(x)) for _ in x] for _ in range(k))); return round(v[int(.025 * k)], 2), round(v[int(.975 * k)], 2)
for name, y in (("whole, contrastive", whole["x"]), ("whole, autoencoder", whole["y"]), ("own part, contrastive", own["x"]), ("own part, autoencoder", own["y"])):
    print(f"{name:24s} rank correlation with strength {rc(top, y):.2f} {ci(top, y)} | with the label's repeatability taken out {part(top, y, R):.2f} | of repeatability itself {rc(R, y):.2f}")
print("strength against repeatability:", round(rc(top, R), 2))
for g in ("Cortex surface area", "Cortex thickness", "Cortex volume", "Deep grey, brainstem"):
    i = [k for k, x in enumerate(n) if kind[x] == g]; f = lambda v: [v[k] for k in i]; print(f"  inside {g:22s} ({len(i)}): whole {rc(f(top), f(whole['x'])):.2f}, own part {rc(f(top), f(own['x'])):.2f}, own part with repeatability out {part(f(top), f(own['x']), f(R)):.2f}")
idx = {x: k for k, x in enumerate(n)}
for g in ("faint third", "middle third", "strong third"): v = [idx[x] for x in d["sets"][g]]; print(f"{g}: own part read, contrastive {sum(own['x'][k] for k in v) / 64:.3f}, autoencoder {sum(own['y'][k] for k in v) / 64:.3f}; whole {sum(whole['x'][k] for k in v) / 64:.3f}, {sum(whole['y'][k] for k in v) / 64:.3f}; ahead by .05: {sum(1 for k in v if whole['delta'][k] >= .05 and whole['lo'][k] > 0)} to {sum(1 for k in v if whole['delta'][k] <= -.05 and whole['hi'][k] < 0)}; repeat {sum(R[k] for k in v) / 64:.2f}")
r = sorted(range(253), key=lambda k: top[k]); print("lesion load is number", r.index(idx["ST128SV"]) + 1, "of 253 from the faintest; among the 192:", sorted(d["sets"]["average"], key=lambda x: top[idx[x]]).index("ST128SV") + 1)
