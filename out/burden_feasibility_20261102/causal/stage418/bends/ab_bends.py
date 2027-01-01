"""Part AB (RULES_AB.md). Saved networks, processors only, group averages only.
  python ab_bends.py part O --adni A --size 2|1 --seed S --jobs J       every saved step of one seed: codes and 8 mm layer, readings
  python ab_bends.py result O --adni A                                  once all parts are there"""
import argparse
import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

SEEDS = {"2": (42, 1, 2), "1": (42, 1, 2, 3, 4, 5)}
HEAD = {"2": {"c": "adni_n4_96_codebatch_predict0_c512_20k_j1p5_aeenc_scanonly_s{}", "a": "adni_n4_96_codebatch_predict0_c512_20k_j1p5_aerecon_scanonly_s{}", "t": "adni_n4_96_uniform_lr3e4_predict0_c512_40k_j1p5_aerecon_scanonly_s{}"},
        "1": {"c": "adni_n4_192_codebatch_predict0_c512_20k_j3_aeenc5_scanonly_s{}", "a": "adni_n4_192_codebatch_predict0_c512_20k_j3_aerecon5_scanonly_s{}"}}
WORDS, HOWS, FORMS = {"c": "contrastive", "a": "autoencoder", "t": "tuned autoencoder"}, ("T1", "FLAIR", "side"), {"p8": "8 mm layer", "code": "codes"}
VIEWS, SPLITS, EVERY, CODE_TOL, NEAR, LEAD = ("t1", "flair"), ("train", "val", "test"), 2000, 1e-2, 2e-3, .03
last = lambda kind: 40000 if kind == "t" else 20000
name = lambda size, kind, seed, step: f"m{size}{kind}{seed}x{step}"



def stops():
    from export406 import STEP

    return STEP


def known(size, kind, seed, step):
    """(stage folder, name, key of the reading with both scans) of an older reading of this very network, or None."""
    if size == "2":
        return ("stage432", f"{dict(c='s', a='q', t='t')[kind]}{seed}", "side") if step == last(kind) else None
    if step == 20000:
        return "stage406", f"{kind}e{seed}", "unread"
    return ("stage406", f"{kind}{seed}", "unread") if step == stops()[seed] else None


def export(a, todo):
    import torch
    import export406 as E
    import export432 as F
    import warm
    from export400 import average

    torch.set_num_threads(a.jobs)
    A, O, size, nets = a.adni, a.o, a.size, {}
    for kind, step in todo:
        s = torch.load(A / "runs" / HEAD[size][kind].format(a.seed) / f"model_{step:05d}.pt", map_location="cpu")
        if s["step"] != step:
            raise SystemExit("A CHECK FAILS: a checkpoint of another step")
        nets[kind, step] = []
        for p in ("encoder.net.", "encoder_v1.net."):
            net = warm.FlatEncoder(1, 96, 512).net if size == "2" else E.network()
            net.load_state_dict({k.removeprefix(p): v for k, v in s["model"].items() if k.startswith(p)})
            nets[kind, step].append(net.eval())
    bank, small = A / ("bank_n4_96" if size == "2" else "bank_n4_192"), np.load(A / "stage212/parcels212.npz")["GEO256"]
    ids = np.concatenate([np.load(bank / f"{s}_ids.npy", allow_pickle=True).astype(str) for s in SPLITS])
    if not np.array_equal(np.load(O / "ids.npy").astype(str), ids):
        raise SystemExit("A CHECK FAILS: other people")
    if size == "2":
        w, cut = F.shares(small), 4
        eight = lambda h: (h.flatten(2) @ w.T).transpose(1, 2).flatten(1)
    else:
        labels, cut = E.boxes_1mm(small), 6
        w = torch.as_tensor(E.shares(labels, 8), dtype=torch.float32)
        if E.check_maps(labels, 8, w, "cpu") > E.MAP_TOL:
            raise SystemExit("A CHECK FAILS: averages of boxes")
        eight = lambda h: average(h, w).flatten(1)
    got = {k: ([[], []], [[], []]) for k in nets}
    for v, view in enumerate(VIEWS):
        banks = [np.load(bank / f"{s}_{view}.npy", mmap_mode="r") for s in SPLITS]
        jobs = [(x, i) for x in banks for i in range(0, len(x), 8)]
        with ThreadPoolExecutor(6) as pool, torch.no_grad():
            load = lambda j: np.asarray(jobs[j][0][jobs[j][1]:jobs[j][1] + 8], np.float32)
            ahead = [pool.submit(load, j) for j in range(min(8, len(jobs)))]
            for j in range(len(jobs)):
                if j + 8 < len(jobs):
                    ahead.append(pool.submit(load, j + 8))
                x, ahead[j] = torch.from_numpy(ahead[j].result())[:, None], None
                for k, pair in nets.items():
                    h = pair[v][:cut](x)
                    got[k][0][v].append(eight(h).numpy()), got[k][1][v].append(pair[v][cut:](h).numpy())
        print(view, "through", len(nets), "networks", flush=True)
    for k in list(nets):
        p8, code = (np.stack([np.concatenate(q) for q in z]) for z in got.pop(k))
        if not (np.isfinite(p8).all() and np.isfinite(code).all()) or np.array_equal(p8[0], p8[1]):
            raise SystemExit("A CHECK FAILS: not finite, or the same for both scans")
        old = known(size, k[0], a.seed, k[1])
        if old:
            with np.load(A / old[0] / f"{old[1]}.npz") as d:
                gap = float((np.abs(code - d["code"]) / np.maximum(d["code"].std(1, keepdims=True), 1e-9)).max())
            if not gap <= CODE_TOL:
                raise SystemExit(f"A CHECK FAILS: {k} gives its saved code only within {gap:.1e}")
            print("known code", k, f"{gap:.1e}", flush=True)
        np.savez(O / f"{name(size, k[0], a.seed, k[1])}.npz", p8=p8, code=code)


def read(O, block):
    """1 - R2, (1 + 1,000 draws, 253 + 12), by the usual reader: read432.read without its other outputs."""
    import bias304 as F
    import read384 as Q
    import read406 as X
    import read420 as B

    p = Q.people_of(O, "all")
    m, (k, wide, _) = B.scaled(p), X.products(O, block)
    unread = lambda pred: F.unread(F.weights(int(p.held.sum()), p.seed), m[p.held], pred[p.held])
    keep = {how: unread(B.predicted(p, *q, m)) for how, q in (("T1", (k[0], wide[0])), ("FLAIR", (k[1], wide[1])), ("side", (k.sum(0), wide.sum(0))))}
    B.put(O / f"parts/{block}.npz", **B.finite(block, keep))


def both(O, one):
    for form in FORMS:
        read(O, f"{form}_{one}")
    os.remove(O / f"{one}.npz")   # this program's own file with rows of people


def part(a):
    from joblib import Parallel, delayed
    import ab_bends as me
    import read406 as X

    if not (a.o / "ids.npy").exists():
        np.save(a.o / "ids.npy", np.load(a.adni / "stage384/ids.npy").astype(str))
    X.people(a.o, a.adni)
    (a.o / "parts").mkdir(exist_ok=True)
    todo = [(kind, step) for kind in HEAD[a.size] for step in range(EVERY, last(kind) + 1, EVERY)]
    todo = [k for k in todo if not all((a.o / f"parts/{f}_{name(a.size, k[0], a.seed, k[1])}.npz").exists() for f in FORMS)]
    if todo:
        export(a, todo)
        Parallel(n_jobs=a.jobs)(delayed(me.both)(a.o, name(a.size, k[0], a.seed, k[1])) for k in todo)
    print("PART DONE", a.size, a.seed, len(todo), flush=True)


def result(a):
    import read415 as P

    O, A, (names, w) = a.o, a.adni, P.groups_of()
    w = w[:, names.index(P.MAIN)]
    said, lines, far = [], [], 0.0
    ends = lambda x: "{:+.3f} [{:+.3f}, {:+.3f}]".format(x[0], *np.percentile(x[1:], (2.5, 97.5)))
    for size, seeds in SEEDS.items():
        r2 = {}
        for kind in HEAD[size]:
            for s in seeds:
                for step in range(EVERY, last(kind) + 1, EVERY):
                    for f in FORMS:
                        with np.load(O / f"parts/{f}_{name(size, kind, s, step)}.npz") as d:
                            for h in HOWS:
                                r2[kind, s, step, f, h] = (1 - d[h]) @ w
                        old = known(size, kind, s, step)
                        if old:
                            with np.load(A / old[0] / f"parts/{f}_{old[1]}.npz") as d:
                                far = max(far, abs(float((1 - d[old[2]])[0] @ w) - r2[kind, s, step, f, "side"][0]))
        errors = {(k, s): {h["step"]: h["heldout_recon"] for h in json.loads((A / "runs" / HEAD[size][k].format(s) / "report.json").read_text())["history"] if h["step"]} for k in HEAD[size] if k != "c" for s in seeds}
        best = {k: min(e, key=e.get) for k, e in errors.items()}
        end = {s: 20000 if size == "2" else stops()[s] for s in seeds}
        lines += ["", f"{size} mm. Best steps by rebuilding error: " + "; ".join(f"{WORDS[k]} {s}: {q:,} ({errors[k, s][q]:.4f}, at the end {errors[k, s][last(k)]:.4f})" for (k, s), q in best.items()), f"contrastive's step: {end}"]
        for f in FORMS:
            for k in HEAD[size]:
                lines.append(f"{size} mm, {FORMS[f]}, {WORDS[k]}, R2 by step (T1/FLAIR/both, mean of the copies): " + "; ".join(f"{q // 1000}k " + "/".join(f"{np.mean([r2[k, s, q, f, h][0] for s in seeds]):.3f}" for h in HOWS) for q in range(EVERY, last(k) + 1, EVERY)))
        rows = {}
        for k in [q for q in HEAD[size] if q != "c"]:
            for when in ("best step", "last step"):
                for own in ("its step", "step 20,000") if size == "1" else ("its step",):
                    for f in FORMS:
                        for h in HOWS:
                            d = np.stack([r2["c", s, end[s] if own == "its step" else 20000, f, h] - r2[k, s, best[k, s] if when == "best step" else last(k), f, h] for s in seeds])
                            rows[k, when, own, f, h] = d
                            lines.append(f"  {size} mm, {FORMS[f]}, {h if h != 'side' else 'both scans'}: contrastive ({own}) minus {WORDS[k]} at its {when}: {ends(d.mean(0))}; pairs " + "; ".join(ends(x) for x in d))
        change = {(f, h): np.mean([r2["a", s, best["a", s], f, h][0] - r2["a", s, last("a"), f, h][0] for s in seeds]) for f in FORMS for h in HOWS}
        lines.append(f"  {size} mm, autoencoder at its best step minus its last: " + "; ".join(f"{FORMS[f]} {h} {x:+.3f}" for (f, h), x in change.items()))
        ok = lambda *key: all(x[0] >= LEAD and np.percentile(x[1:], 2.5) > 0 for x in rows["a", "best step", "its step", *key])
        said += [(size, "ab1", ok("p8", "side")), (size, "ab2", ok("code", "T1") and ok("code", "FLAIR"))]
    if far > NEAR:
        raise SystemExit(f"A CHECK FAILS: known readings come out {far:.1e} away")
    top = [f"{q}: {'HOLDS' if all(g for _, r, g in said if r == q) else 'FAILS'} (" + ", ".join(f"{z} mm {'holds' if g else 'fails'}" for z, r, g in said if r == q) + ")" for q in ("ab1", "ab2")]
    text = "\n".join([*top, f"known readings of the last steps come out again within {far:.1e}", *lines])
    (O / ".new.txt").write_text(text + "\n")
    os.replace(O / ".new.txt", O / "best_step.txt")
    print(text + "\nRESULT DONE", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=("part", "result"))
    p.add_argument("o", type=Path)
    p.add_argument("--adni", type=Path, required=True)
    p.add_argument("--size", choices=("1", "2"))
    p.add_argument("--seed", type=int)
    p.add_argument("--jobs", type=int, default=8)
    a = p.parse_args()
    {"part": part, "result": result}[a.cmd](a)
