"""The second program: the words counted again from the resamples. Shares no code with own447.py.   python recount447.py draws.npz result.json"""
import json
import sys

import numpy as np

d, r = np.load(sys.argv[1]), json.load(open(sys.argv[2]))
pairs = {"RULE 1": ("n", "b"), "RULE 2": ("o", "b"), "RULE 3, what small matches bring the contrastive network": ("n", "c"), "RULE 3, what small matches bring the autoencoder": ("b", "e"), "RULE 4": ("y", "z")}
far = 0.0
pick = np.random.default_rng(0).integers(0, 3, size=(1000, 3))
for name, q in r["rules"].items():
    ((x, y),) = [v for k, v in pairs.items() if name.startswith(k)]
    part = name.split(" | ")[1]
    gap = d[f"{x}|side|{part}"].astype(float) - d[f"{y}|side|{part}"]
    each, drawn = [float(v) for v in gap[:, 0]], sorted(float(np.mean([gap[n, i + 1] for n in pick[i]])) for i in range(1000))
    at = lambda p: (lambda t: drawn[int(t)] + (t - int(t)) * (drawn[min(int(t) + 1, 999)] - drawn[int(t)]))(p * 999)
    mean, low, high = sum(each) / 3, at(.025), at(.975)
    far = max(far, abs(mean - q["lead"]), abs(low - q["interval"][0]), abs(high - q["interval"][1]), *(abs(a - b) for a, b in zip(each, q["each network"])))
    up = mean >= .015 and low > 0 and all(v > 0 for v in each)
    word = ("YES" if up else "NOT SHOWN") if name.startswith("RULE 3") else "LEADS" if up else "ABOUT THE SAME" if -.015 < low and high < .015 else "CAN'T TELL"
    print(name, "->", word)
    if word != q["word"] or far > 1e-9:
        raise SystemExit(f"DOES NOT AGREE: {name}: {word} against {q['word']}, distance {far:.1e}")
print(f"agrees, {len(r['rules'])} words, largest distance {far:.1e}")
