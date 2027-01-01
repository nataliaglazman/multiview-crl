"""Counts the verdict again from the group numbers in back/result.json (rounded to 4 places), and a few additions after the result. No person's number is in it."""
import json, numpy as np
d = json.load(open("back/result.json")); n = d["names"]; F, R, O = (np.array(d[k]) for k in ("forecast", "reading", "reading_own")); S = d["structures"]
k = {t: [i for i, x in enumerate(n) if x.startswith(t)] for t in ("contrastive", "autoencoder", "untrained", "patterns")}
f, r, o = (np.stack([x[k[t]].mean(0) for t in ("contrastive", "autoencoder")]) for x in (F, R, O)); c = lambda a, b: np.corrcoef(a.ravel(), b.ravel())[0, 1]
print("program's r", d["verdict"]["main"], "recounted r %.4f gap %.4f" % (c(f, r), abs(f - r).mean()))
print("ADDITIONS after the result:"); print("without the lateral ventricles r %.3f gap %.3f" % (c(f[..., 1:], r[..., 1:]), abs(f - r)[..., 1:].mean()))
print("four fluid spaces r %.3f; six deep structures: largest forecast %.3f, largest reading %.3f" % (c(f[..., :4], r[..., :4]), f[..., 4:].max(), r[..., 4:].max()))
print("against the own part before the rest is taken out: r %.3f gap %.3f" % (c(f, o), abs(f - o).mean()))
print("same side, misses (reading .10 or more, forecast under)", int(((r >= .1) & (f < .1)).sum()), "of", int((r >= .1).sum()), "; false alarms", int(((r < .1) & (f >= .1)).sum()))
for t in ("contrastive", "autoencoder"):
    for i in k[t]: print(n[i], "forecast", F[i, :, :4].round(2).tolist(), "reading", R[i, :, :4].round(2).tolist())
for x in ("people", "told_by_the_rest", "spread", "pure", "noise", "maps_agree", "maps_ratio", "loudness"): print(x, d[x])
print("reading_own contrastive", o[0].round(2).tolist()); print("reading_own autoencoder", o[1].round(2).tolist())
for t in ("untrained", "patterns"): print("reading_own", t, O[k[t]].mean(0).round(2).tolist())
