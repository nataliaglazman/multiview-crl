"""Stage 425, the second program: the main numbers again, without score425.py's reader. usage: python recount425.py O GIF_FOLDER BANK
Reads the GIF volumes again (plain text search), and has its own head size line, study means, ridge, Gaussian kernel and R2 inside the studies. Shared: the fold of each person, the draws and the kept list of
measures (score425.People). The intervals and the bias are counted again from draws.npz. Prints group numbers only; ends with RECOUNT AGREES or RECOUNT DIFFERS."""
import json
import re
import sys
from pathlib import Path

import numpy as np

import score425 as S

O, gif, bank = map(Path, sys.argv[1:4])
p, L = S.People(O), S.LIST
ids = np.load(bank / "train_ids.npy", allow_pickle=True).astype(str)[p.rows]
want = [(n, v) for g in S.GROUPS for n, v in L[g].items()]
want = [x for x, u in zip(want, p.use) if u]
y, head = np.zeros((len(ids), len(want))), np.zeros(len(ids))
for i, name in enumerate(ids):
    study, who, visit = name.split("/")
    files = [f for f in (gif / study / "derivatives/GIF" / who / visit).rglob("*_XML.xml") if f.stat().st_size > 1000]
    text = files[0].read_text()
    text = text[text.index("<labels>") : text.index("</labels>")]
    ml = {a.strip(): float(b) for a, b in re.findall(r"<name>([^<]*)</name>.*?<volumeProb>([^<]*)</volumeProb>", text, re.S)}
    y[i] = [np.log(1 + 1000 * sum(ml[x] for x in v)) for _, v in want]
    head[i] = np.log(sum(v for k, v in ml.items() if not k.startswith(("Non-Brain", "NonBrain"))))
for s in set(p.study):
    on = p.study == s
    lo, mid, hi = np.percentile(y[on], [25, 50, 75], axis=0)
    y[on] = np.minimum(np.maximum(y[on], mid - 5 * (hi - lo) / 1.349), mid + 5 * (hi - lo) / 1.349)
    lo, mid, hi = np.percentile(head[on], [25, 50, 75])
    head[on] = np.minimum(np.maximum(head[on], mid - 5 * (hi - lo) / 1.349), mid + 5 * (hi - lo) / 1.349)
far_y = max(float(np.abs(y - p.y).max()), float(np.abs(head - p.head).max()))


def centre(x, fit):
    x = x.copy()
    for s in set(p.study):
        x[p.study == s] -= x[fit][p.study[fit] == s].mean(0)
    return x


def left_out(lam, u, y, penalties, own):
    """Per penalty and column the summed left-out error; own: what the mean adds to each person's leverage."""
    t, errors = u.T @ y, []
    for a in penalties:
        h = lam / (lam + a)
        errors.append((((y - u @ (h[:, None] * t)) / (1 - own - (u**2) @ h)[:, None]) ** 2).sum(0))
    return np.array(errors)


def predict(x_fit, x_out, y_fit):
    n = len(x_fit)
    lam, u = np.linalg.eigh(x_fit @ x_fit.T)
    lam = np.where(lam > lam[-1] * 1e-10, lam, 0)
    mean, z = y_fit.mean(0), y_fit - y_fit.mean(0)
    ridge = np.logspace(-3, 5, 17)
    a = ridge[left_out(lam, u, z, ridge, 1 / n).argmin(0)]
    coef = u @ ((u.T @ z) / (lam[:, None] + a))
    out, rest = mean + x_out @ (x_fit.T @ coef), z - x_fit @ (x_fit.T @ coef)
    dist = lambda b: np.maximum((b**2).sum(1)[:, None] + (x_fit**2).sum(1) - 2 * b @ x_fit.T, 0)
    d_fit, d_out, errors, fits = dist(x_fit), dist(x_out), [], []
    for width in (1 / 16, 1 / 8, 1 / 4, 1 / 2, 1, 2, 4):
        lam, u = np.linalg.eigh(np.exp(-width * d_fit / x_fit.shape[1]))
        lam, k = np.maximum(lam, 0), np.exp(-width * d_out / x_fit.shape[1])
        light = (1e-3, 1e-2, 1e-1, 1, 10, 100)
        errors.extend(left_out(lam, u, rest, light, 0))
        fits.extend(k @ (u @ ((u.T @ rest) / (lam + b)[:, None])) for b in light)
    best = np.array(errors).argmin(0)
    return out + np.stack(fits)[best, :, np.arange(len(best))].T


def reading(name):
    with np.load(O / f"codes/{name}.npz") as d:
        place = {r: i for i, r in enumerate(d["rows"])}
        x = np.concatenate([d["code"][0], d["code"][1]], axis=1)[[place[r] for r in p.rows]].astype(np.float64)
    seen, pred = np.zeros(y.shape), np.zeros(y.shape)
    for fit, out in p.folds:
        c = centre(x, fit)
        t, h = centre(y, fit), centre(head[:, None], fit)
        t = t - h @ (h[fit].T @ t[fit] / (h[fit] ** 2).sum())
        c, t = c / c[fit].std(0), t / t[fit].std(0)
        pred[out], seen[out] = predict(c[fit], c[out], t[fit]), t[out]
    total = sum(((seen[p.study == s] - seen[p.study == s].mean(0)) ** 2).sum(0) for s in set(p.study))
    r2 = 1 - ((seen - pred) ** 2).sum(0) / total
    return (r2[p.kind == S.GROUPS[0]].mean() + r2[p.kind == S.GROUPS[1]].mean()) / 2


res = json.loads((O / "result.json").read_text())
new = {k: [reading(f"{k}{s}") for s in S.SEEDS] for k in S.KINDS}
with np.load(O / "draws.npz") as d:
    draws = {k: d[k] for k in d.files}
far_r = max(abs(new[k][i] - draws[f"read_{k}"][i, 0]) for k in S.KINDS for i in range(3))
pick, far_i = np.random.default_rng([406, 3]).integers(0, 3, (S.DRAWS, 3)), 0.0
for key, one, two in (("a", "read_n", "read_a"), ("c", "read_n", "read_c"), ("r", "read_n", "read_r"), ("bias c", "bias_c", "bias_n")):
    gap = draws[one] - draws[two]
    again = [np.mean([gap[c, i + 1] for c in pick[i]]) for i in range(S.DRAWS)]
    mine = [gap[:, 0].mean(), np.percentile(again, 2.5), np.percentile(again, 97.5)]
    far_i = max(far_i, float(np.abs(np.array(mine) - res["gaps"][key]).max()))
    if key != "bias c":
        print(f"small matches minus {S.KINDS[key]}: {np.mean(new['n']) - np.mean(new[key]):+.4f}, pairs " + " ".join(f"{a - b:+.4f}" for a, b in zip(new["n"], new[key])))
    else:
        print(f"bias, one match minus small matches: {mine[0]:+.4f}")
for k in S.KINDS:
    print(f"read {S.KINDS[k]}: {np.mean(new[k]):.4f}")
print(f"largest distance to the first program: measures {far_y:.1e}, readings {far_r:.1e}, gaps and intervals {far_i:.1e}")
print("RECOUNT AGREES" if far_y < 1e-9 and far_r < 5e-4 and far_i < 1e-9 else "RECOUNT DIFFERS")
