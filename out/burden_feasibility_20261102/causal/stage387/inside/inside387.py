"""Rules: RULES.md.   python inside387.py test | run OUT.csv GROUP...   (GROUP: ALL-11 rebuild untrained pixels FOUR-11 FOUR-7) | result OUT.csv"""
import csv
import functools
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import read332 as Rd  # noqa: E402
import scenes332 as S  # noqa: E402
import train332 as T  # noqa: E402

BANKS, SEEDS, N, KEEP = Path("/data/natalia/synthetic_banks"), list(range(1, 11)), 3000, .40
GRID = 10. ** np.arange(-8, 3.5, .5)
COLUMNS = ["group", "factor", "seed", *(f"{m}_{l}" for m in ("code_stage", "code_line", "last_conv", "conv_before") for l in S.LOOKS), "code_saved_low"]


@functools.lru_cache(1)
def new_parts():
    p = [S.parts("held-out", 1229, pool, 1000, dtype=torch.float64) for pool in range(6)]
    return {k: (torch.cat if torch.is_tensor(p[0][k]) else np.concatenate)([q[k] for q in p]) for k in p[0]}


@functools.lru_cache(2)
def pictures(name):
    p = new_parts()
    return (torch.round(S.compose(p, S.SETS[name]) * 1e4) / 1e4).float(), p["own"]


def line(x, y, fit=N):
    """Ridge, fitted on the first rows and scored on the rest: R2, and whether the penalty lies on the grid's edge."""
    x, y = torch.as_tensor(np.asarray(x, np.float64)), torch.as_tensor(np.asarray(y, np.float64))
    m, sd = x[:fit].mean(0), x[:fit].std(0, unbiased=False)
    x = ((x - m) / sd.clamp_min(1e-12))[:, sd > 1e-6].clamp(-20, 20)   # the brain studies' cuts (read384.py): the autoencoders have nearly dead numbers
    x = (x - x[:fit].mean(0)) / x[:fit].std(0, unbiased=False)
    a, b, ya = x[:fit], x[fit:], y[:fit] - y[:fit].mean()
    if a.shape[1] < fit:
        lam, v = torch.linalg.eigh(a.T @ a)
        good = lam > lam.max() * 1e-13
        lam, v = lam[good], v[:, good]
        u = a @ v / lam.sqrt()
    else:
        lam, u = torch.linalg.eigh(a @ a.T)
        good = lam > lam.max() * 1e-13
        lam, u = lam[good], u[:, good]
    new, uy = b @ (a.T @ u) / lam.sqrt(), u.T @ ya   # new: the scoring rows on the same directions, times sqrt(lam)
    best = None
    for i, g in enumerate(GRID * float(lam.sum()) / fit):
        s = lam / (lam + g)
        e = ((ya - u @ (s * uy)) / (1 - (u ** 2) @ s - 1 / fit)).square().mean()
        if best is None or e < best[0]:
            best = e, i, g
    out = new @ (lam.sqrt() / (lam + best[2]) * uy) + y[:fit].mean()
    return float(1 - (y[fit:] - out).square().sum() / (y[fit:] - y[fit:].mean()).square().sum()), best[1] in (0, len(GRID) - 1)


@torch.no_grad()
def layers(weights, x):
    """One encoder on scenes x 64 x 64: the convolution before the last, the last one, the code."""
    got = []
    for part in x.split(500):
        h, keep = part[:, None], []
        for w, b in zip(weights[:8:2], weights[1:8:2]):
            h = F.gelu(F.conv2d(h, w, b, stride=2, padding=1))
            keep.append(h.flatten(1))
        got.append((keep[2], keep[3], keep[3] @ weights[8].T + weights[9]))
    return [torch.cat(g).numpy() for g in zip(*got)]


def folder(group, factor):
    return BANKS / (f"stage341/rebuild_{factor}05" if group == "rebuild" else f"stage387/{group}_{factor}")


def nets(group, factor):
    """The weights (first axis: 2 x run + look), the saved codes of the old scenes and the saved reading."""
    where, step = folder("ALL-11" if group == "untrained" else group, factor), 0 if group == "untrained" else 50000
    run, reads = np.load(where / "run.npz"), np.load(where / "reads.npz")
    if group == "untrained":
        w = list(T.Networks(SEEDS, 11).weights)
    else:
        state = torch.load(where / "state.pt", map_location="cpu", weights_only=False)
        assert state["done"] == 50000 and state["what"]["seeds"] == SEEDS and state["what"]["set"] == f"{factor}05" and not state["what"]["quarter"]
        w = [state["net"][f"weights.{i}"] for i in range(10)]
    low = reads["r2"][reads["steps"].tolist().index(step)][:, :, S.FACTORS.index(factor)].min(1) if step in reads["steps"] else [np.nan] * 10
    return [q.detach() for q in w], run["codes"][run["steps"].tolist().index(step)], low


def run(out, groups):
    done = {tuple(r[:3]) for r in csv.reader(open(out))} if out.exists() else set()
    if not done:
        csv.writer(open(out, "w")).writerow(COLUMNS)
    for group in groups:
        for factor in S.FAINT:
            if os.environ.get("ONLY", factor) != factor:
                continue
            t, j = time.time(), S.FACTORS.index(factor)
            x, own = pictures(f"{factor}05")
            if "ONLY" in os.environ:
                new_parts.cache_clear()   # spares 1.5 GB
            if group == "pixels":
                if (group, factor, "0") not in done:
                    r = [line(x[:, l].flatten(1).numpy(), own[:, j]) for l in range(2)]
                    csv.writer(open(out, "a")).writerow([group, factor, 0, *[""] * 4, *(f"{q[0]:.4f}" for q in r), "", "", ""])
                    print(time.strftime("%T"), group, factor, r, flush=True)
                continue
            weights, saved, low = nets(group, factor)
            old, gaps = S.held_out(f"{factor}05")["pictures"], []
            if group.startswith("FOUR"):
                import scenes387 as M
                old = M.held_out(f"{factor}05", M.FOUR[f"{factor}05"])["pictures"]
            for r, seed in enumerate(SEEDS):
                if (group, factor, str(seed)) in done:
                    continue
                v = {m: [] for m in "abcd"}
                for l in range(2):
                    w = [q[2 * r + l] for q in weights]
                    c = layers(w, old[:, l])[2]
                    gaps.append(float((np.abs(c - saved[r, l]) / saved[r, l].std(0)).max()))
                    if not gaps[-1] < .01:
                        raise SystemExit(f"A CHECK FAILS: {group} {factor} {seed} gives its saved codes only within {gaps[-1]}")
                    before, last, code = layers(w, x[:, l])
                    v["a"].append((float(Rd.read(code[N:N + 1000], own[N:N + 1000])[j]), False))
                    for k, z in (("b", code), ("c", last), ("d", before)):
                        v[k].append(line(z, own[:, j]))
                csv.writer(open(out, "a")).writerow([group, factor, seed, *(f"{q[0]:.4f}" for m in "abcd" for q in v[m]), f"{low[r]:.4f}"])
                print(time.strftime("%T"), group, factor, seed, {m: [round(q[0], 3) for q in v[m]] for m in v}, "saved", round(float(low[r]), 3), "penalty on the edge" if any(q[1] for m in "cd" for q in v[m]) else "", flush=True)
            print(time.strftime("%T"), "DONE", group, factor, f"{time.time() - t:.0f} s, largest gap to the saved codes {max(gaps, default=0):.1e}", flush=True)


def result(out):
    rows = [r for r in csv.DictReader(open(out)) if r["group"] != "pixels"]
    low = lambda r, m: min(float(r[f"{m}_{l}"]) for l in S.LOOKS)
    start = {(r["factor"], r["seed"]): low(r, "last_conv") for r in rows if r["group"] == "untrained"}
    show = lambda q, m: "{:.3f} [{:.3f}, {:.3f}]".format(np.mean([low(r, m) for r in q]), min(low(r, m) for r in q), max(low(r, m) for r in q))
    print("factor | group | networks | code, stage's reader | code, line | last conv | conv before (mean [lowest, highest], the lower look) | last conv >= .40 | no more than .10 under the start")
    word = {}
    for f in (*S.FAINT, "both"):
        mine = [r for r in rows if f in (r["factor"], "both")]
        for name, q in (("ALL-11, code misses", [r for r in mine if r["group"] == "ALL-11" and low(r, "code_stage") < KEEP]), ("ALL-11, code keeps", [r for r in mine if r["group"] == "ALL-11" and low(r, "code_stage") >= KEEP]),
                        *((g, [r for r in mine if r["group"] == g]) for g in ("FOUR-11", "FOUR-7", "rebuild", "untrained"))):
            if not q:
                print(f, "|", name, "| 0"); continue
            held, stays = sum(low(r, "last_conv") >= KEEP for r in q), sum(low(r, "last_conv") >= start[r["factor"], r["seed"]] - .10 for r in q)
            print(f, "|", name, "|", len(q), "|", " | ".join(show(q, m) for m in ("code_stage", "code_line", "last_conv", "conv_before")), "|", held, "|", stays)
            if name == "ALL-11, code misses":
                word[f] = (held, stays, len(q))
    held, stays, n = word["both"]
    print(f"RULE 1 STILL INSIDE: {held} of {n}: {'YES' if held >= .8 * n else 'NO'}\nRULE 2 TRAINING DOESN'T REMOVE IT: {stays} of {n}: {'YES' if stays >= .8 * n else 'NO'}")
    for f in S.FAINT:
        print("by factor", f, word.get(f))
    other = [(r["factor"], r["seed"]) for r in rows if r["group"] == "ALL-11" and (low(r, "code_stage") < KEEP) != (float(r["code_saved_low"]) < KEEP)]
    print("ALL-11 networks that change side against the stage's saved reading:", other)


def test():
    from sklearn.linear_model import Ridge
    r = np.random.default_rng(0)
    for p in (50, 700):
        x = r.standard_normal((600, p)) * np.exp(r.standard_normal(p)); y = x[:, :5] @ np.ones(5) / 3 + r.standard_normal(600)
        a, sd = x[:400].mean(0), x[:400].std(0)
        z, best = (x - a) / sd, None
        for g in GRID * p:   # by brute force: leave-one-out by refitting on every tenth row is too coarse, so refit for all
            e = np.mean([(y[i] - Ridge(alpha=g, solver="cholesky").fit(np.delete(z[:400], i, 0), np.delete(y[:400], i)).predict(z[i:i + 1])[0]) ** 2 for i in range(0, 400, 1)]) if p == 50 else 0
            best = min(best or (np.inf, 0), (e, g))
        got = line(x, y, 400)
        if p == 50:
            q = Ridge(alpha=best[1]).fit(z[:400], y[:400]).predict(z[400:]); print(got, 1 - ((y[400:] - q) ** 2).sum() / ((y[400:] - y[400:].mean()) ** 2).sum())
        else:
            print(got, [round(Ridge(alpha=g).fit(z[:400], y[:400]).score(z[400:], y[400:]), 6) for g in GRID * p][-12:])
    print("nothing to find:", line(r.standard_normal((6000, 1024)), r.standard_normal(6000)))


if __name__ == "__main__":
    torch.manual_seed(0)
    test() if sys.argv[1] == "test" else result(Path(sys.argv[2])) if sys.argv[1] == "result" else run(Path(sys.argv[2]), sys.argv[3:])
