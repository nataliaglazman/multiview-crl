"""bends/RULES_W.md. Simulated people, processor only.   py26.sh inside_W.py"""
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

S = Path(__file__).resolve().parent
C, D = S.parents[1], S.parents[2]
sys.path[:0] = [str(C / f"stage{k}") for k in (267, 277, 413, 302, 296, 326)]
RUN = "ssl_aeenc_scanonly_t104_causal_nofield_fixedpos_s302a_quiet398_{}_codebatch_predict0_c512_20k_s{}"
KINDS = {"random": ("nb1999", "new_512_{}_course.npz", (6, 7, 8, 9)), "look-alikes": ("alike413_nb31", "alikeA_512_{}_course.npz", (6, 7, 8))}
STEPS, SCANS, KEPT = (2000, 4000, 20000), ("T1", "FLAIR"), S / "inside_W.json"


def read(job):
    import os

    import wide413
    os.sched_setaffinity(0, range(os.cpu_count()))
    return wide413.read(job)


def through(net, x):
    """The 1,000 scans: the code and the layer in boxes."""
    import torch
    import torch.nn.functional as F

    code, box = [], []
    with torch.no_grad():
        for i in range(0, len(x), 50):
            h = net[:4](torch.from_numpy(x[i:i + 50])[:, None])
            if h.shape[1:] != (32, 16, 16, 16):
                raise SystemExit("A CHECK FAILS: another layer")
            box.append(F.avg_pool3d(h, (2, 2, 4)).flatten(1).numpy()), code.append(net[4:](h).numpy())
    return np.concatenate(code), np.concatenate(box)


def main():
    import bundle277
    import torch
    import warm

    import wide413

    names, own = wide413.truth()
    scans = [np.load(D / f"bank_causal_nofield_fixedpos_s302a_quiet398/test_{v}.npy").astype(np.float32) for v in ("t1_04", "flair")]
    done = json.loads(KEPT.read_text()) if KEPT.exists() else {}
    with ProcessPoolExecutor(4) as pool:
        for kind, (tag, file, seeds) in KINDS.items():
            for s in seeds:
                run = D / "runs" / RUN.format(tag, s)
                with np.load(C / "stage413/codes" / file.format(s)) as d:
                    saved = {t: d[f"test_{t}"] for t in STEPS}
                model = bundle277.load(run, "cpu", trained=False)[1]
                for t in (0, *STEPS):
                    if f"{kind}|{s}|{t}" in done:
                        continue
                    if t:
                        state = torch.load(run / f"model_{t:05d}.pt", map_location="cpu")
                        if state["step"] != t:
                            raise SystemExit("A CHECK FAILS: another step")
                        model.load_state_dict(state["model"])
                    got = [through(e.net.eval(), x) for e, x in zip((model.encoder, model.encoder_v1), scans)]
                    gap = max(float((np.abs(g[0] - q).max(0) / q.std(0)).max()) for g, q in zip(got, saved[t])) if t else 0.0
                    if not gap < .01:
                        raise SystemExit(f"A CHECK FAILS: {kind} {s} {t} gives other codes, gap {gap}")
                    r = list(pool.map(read, [(x.astype(np.float64), own) for g in got for x in g]))
                    done[f"{kind}|{s}|{t}"] = {"gap": gap, **{f"{w}|{v}": r[2 * i + j] for i, v in enumerate(SCANS) for j, w in enumerate(("code", "inside"))}}
                    KEPT.write_text(json.dumps(done))
                    print(kind, s, t, "read, code gap", f"{gap:.1e}", flush=True)
    result(names, done)


def result(names, done):
    i = names.index("spot")
    v = lambda k, s, t, w, q="T1": done[f"{k}|{s}|{t}"][f"{w}|{q}"][i]
    lines = [f"largest gap to the saved codes, in spreads: {max(d['gap'] for d in done.values()):.1e}", "", "the spot's own part (R2) at step 0 | 2,000 | 4,000 | 20,000"]
    for k, (_, _, seeds) in KINDS.items():
        for w in ("code", "inside"):
            for q in SCANS:
                x = np.array([[v(k, s, t, w, q) for t in (0, *STEPS)] for s in seeds])
                lines += [f"{k}, {w}, {q}: mean " + " | ".join(f"{e:.3f}" for e in x.mean(0)) + "; seeds " + "; ".join(f"{s}: " + " ".join(f"{e:.3f}" for e in h) for s, h in zip(seeds, x))]
    lines += ["", "the other seven factors, mean R2 at step 0 | 2,000 | 4,000 | 20,000 (described)"]
    for k, (_, _, seeds) in KINDS.items():
        for w in ("code", "inside"):
            lines += [f"{k}, {w}, {q}: " + " | ".join(f"{np.mean([np.delete(done[f'{k}|{s}|{t}'][f'{w}|{q}'], i).mean() for s in seeds]):.3f}" for t in (0, *STEPS)) for q in SCANS]
    fall = {w: np.array([v("random", s, 4000, w) - v("random", s, 20000, w) for s in (6, 7, 8, 9)]) for w in ("code", "inside")}
    w1 = (fall["code"] > .05) & (fall["inside"] < fall["code"] / 2)
    more = np.array([v("random", s, 20000, "inside") - v("random", s, 20000, "code") for s in (6, 7, 8, 9)])
    apart = np.array([v("look-alikes", s, 20000, "inside") - v("random", s, 20000, "inside") for s in (6, 7, 8)])
    say = lambda x: ", ".join(f"{e:+.3f}" for e in x)
    lines += ["", f"w1 {'HOLDS' if w1.sum() >= 3 else 'FAILS'} ({w1.sum()} of 4): from T1, step 4,000 to 20,000, the code falls by {say(fall['code'])}, the inside by {say(fall['inside'])}",
              f"w2 {'HOLDS' if (more >= .15).sum() >= 3 else 'FAILS'} ({(more >= .15).sum()} of 4): at 20,000, T1, inside minus code {say(more)}",
              f"w3 {'HOLDS' if (np.abs(apart) <= .10).all() else 'FAILS'}: at 20,000, T1, look-alikes' inside minus random partner's {say(apart)}"]
    (S / "inside_W.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines) + "\nPART W DONE", flush=True)


if __name__ == "__main__":
    import inside_W

    inside_W.main()
