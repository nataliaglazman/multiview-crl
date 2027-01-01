"""Stage 302: the items its rules list as "described, no verdict" that the scorer leaves out. No rule reads them.

    describe302.py effect    the own part's image effect on rung A, beside burden's (stage 278's effect.py, 120 test subjects)
    describe302.py graph     PC on the factors read from the W code, and from W joined with Rr's code (the repository's
                             evaluate_arrays: held-out linear readout on 700 subjects, Fisher-z PC on the other 300)
    describe302.py course    the spot's own part in every kept checkpoint of the 30 runs (audit302.py's reader)
    describe302.py graph wr  the same with the added arm Wr in Rr's place; course wr: the checkpoints of its ten runs

Run from the repository root with test302.sh's PYTHONPATH. Writes run/described_{effect,graph,course}.json and .txt
(with wr: described_{graph,course}_wr).
"""

import json
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

S = Path(__file__).resolve().parent
D = S.parents[1]
ROOT = D.parents[1]
sys.path.insert(0, str(S))
import audit302 as A  # noqa: E402  (the run names and its kernel reader)

STEPS = range(2000, 20001, 2000)


def out(name, report, lines):
    (S / "run" / f"described_{name}.json").write_text(json.dumps(report, indent=1) + "\n")
    (S / "run" / f"described_{name}.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines), flush=True)


def effect():
    sys.path[:0] = [str(D / "causal" / "stage278"), str(D), str(ROOT)]
    import effect as E
    import spot302 as S2

    S2.configure({"gain": S2.RUNGS["a"], "no_room": "redraw"})  # before the pool starts: the workers are forked copies
    E.FACTORS["spot"], E.OWN_SD["spot"] = S2.DIM, 1.0
    report = E.measure(120, 6, {n: 1.0 for n in E.FACTORS if n != "spot"}, None, ["burden", "spot"])
    parts = report["parts"]
    ratio = parts["spot"]["E"] / parts["burden"]["E"]
    out("effect", report, ["Rung A: image effect of the own parts (stage 278's measure)", E.show(report),
                           f"the spot's own part against burden's: {ratio:.2f} (stage 283's bank L: 0.43)"])


def _graph(job):
    from eval.causal.run_causal_recovery import evaluate_arrays

    arm, seed, view, x, z, adj, names = job
    r = evaluate_arrays(x, z, adj, alphas=(0.01,), holdout_readout=True, diagnostic_alpha=0.01, factor_names=names)
    g, truth = np.array(r["best"]["adjacency"]), np.array(r["true_skeleton"])
    j = names.index("spot")
    return {"arm": arm, "seed": seed, "view": view, "f1": r["best"]["f1"], "link": int(g[0, j]), "wrong at the spot": int((g[j] & ~truth[j].astype(bool)).sum()),
            "wrong links": [f"{names[a]}-{names[b]}" for a in range(len(names)) for b in range(a) if g[a, b] and not truth[a, b]],
            "true edges": int((g & truth).sum() // 2), "wrong edges": int((g & (1 - truth)).sum() // 2),
            "spot-brain correlation as read": r["factors"][j]["readout_test_r2"]}


def graph(partner="rr"):
    sys.path[:0] = [str(D), str(ROOT)]
    import effect302

    jobs, both = [], f"W + {partner.capitalize()}"
    for seed in A.SEEDS:
        w, r = A.load(A.RUNS["w", seed]), A.load(A.RUNS[partner, seed])
        names, z, adj = json.loads(str(w["meta"]))["content_factor_names"], w["z_content"].astype(float), w["causal_adj"]
        if seed == A.SEEDS[0]:
            jobs.append(("true factors", 0, "-", z, z, adj, names))
        for view, key in (("T1", "emb_view1"), ("FLAIR", "emb_view2")):
            bw, br = effect302.block(w[key]), effect302.block(r[key])
            order = np.random.default_rng(302 + seed).permutation(len(br))
            for arm, x in (("W alone", bw), (both, np.c_[bw, br]), (both + " shuffled", np.c_[bw, br[order]])):
                jobs.append((arm, seed, view, x, z, adj, names))
    with ProcessPoolExecutor(6, initializer=A.free) as pool:
        rows = list(pool.map(_graph, jobs))
    lines = [f"PC on factors read from the codes: alpha .01, 300 held-out subjects; the true skeleton has {int(np.array(jobs[0][5]).sum())} edges",
             "arm               graphs  true edges  wrong edges  F1    brain-spot found  wrong edges at the spot  the spot's value, held-out R2"]
    for arm in ("true factors", "W alone", both, both + " shuffled"):
        cell = [r for r in rows if r["arm"] == arm]
        mean = {k: np.mean([r[k] for r in cell]) for k in cell[0] if k not in ("arm", "seed", "view", "wrong links")}
        lines.append(f"{arm:17s} {len(cell):6d} {mean['true edges']:11.2f} {mean['wrong edges']:12.2f}  {mean['f1']:.2f} {mean['link']:12.2f} "
                     f"{mean['wrong at the spot']:22.2f} {mean['spot-brain correlation as read']:25.2f}")
    lines.append("graphs with each wrong link (of 20: ten seeds, two views)")
    for arm in ("W alone", both, both + " shuffled"):
        cell = [r for r in rows if r["arm"] == arm]
        found = Counter(link for r in cell for link in r["wrong links"])
        spot = [r for r in cell if r["wrong at the spot"]]
        lines.append(f"{arm:17s} " + ", ".join(f"{k} {v}" for k, v in found.most_common()) + f"; a wrong link at the spot in {len(spot)} graphs, {len({r['seed'] for r in spot})} seeds")
    out("graph" + ("" if partner == "rr" else f"_{partner}"), rows, lines)


def _course(job):
    label, x, y = job
    return label, A.ridge(x.astype(float), y.astype(float))


def course(only=None):
    import torch
    import warm

    device, start, jobs, banks = torch.device("cuda"), time.monotonic(), [], {}
    own = A.load(A.RUNS["w", 6])["z_own"][:, 3]
    arms = [only] if only else ["w", "rn", "rr"]
    for (arm, seed), name in A.RUNS.items():
        if arm not in arms:
            continue
        run = D / "runs" / name
        report, model, pool, residual, _ = warm.load_ae_run(run, device, trained=True)
        a = report["args"]
        if a["bank"] not in banks:
            banks.clear()
            bank = warm.Bank(str(ROOT / a["bank"]), "test", a["t1key"], 1000, residual)
            banks[a["bank"]] = [bank.images(np.arange(s, min(s + 125, 1000)), device).cpu() for s in range(0, 1000, 125)]
        for step in STEPS:
            state = torch.load(run / f"model_{step:05d}.pt", map_location="cpu")
            model.load_state_dict(state["model"])
            pool.load_state_dict(state["pool"])
            views = [[], []]
            with torch.no_grad():
                for x in banks[a["bank"]]:
                    h = model._encode(x.to(device), 2, None)
                    code = torch.cat([pool.head(p) for p in pool.pooled(h)], 0)[:, : pool.units].cpu().numpy()
                    for v, part in enumerate(np.split(code, 2)):
                        views[v].append(part)
            codes = [np.concatenate(v) for v in views]
            if step == 20000:
                kept = A.load(name)
                gap = max(float(np.abs(codes[v] - kept[k]).max() / kept[k].std()) for v, k in enumerate(("emb_view1", "emb_view2")))
                if gap > 1e-3:
                    raise SystemExit(f"{name}: the last checkpoint's code is not the bundle's (largest gap {gap:.1e} SD)")
            jobs += [((arm, seed, step), c, own) for c in codes]
        print(f"encoded {name} at {time.monotonic() - start:.0f} s", flush=True)
    reads = {}
    with ProcessPoolExecutor(6, initializer=A.free) as pool_:
        for label, r in pool_.map(_course, jobs, chunksize=8):
            reads[label] = min(r, reads.get(label, np.inf))
    lines = ["The spot's own part over training (lower view, audit302.py's reader): median of ten seeds (codes at .40 or more)",
             "step   " + " ".join(f"{s // 1000:>9d}k" for s in STEPS)]
    for arm in arms:
        grid = np.array([[reads[arm, s, step] for step in STEPS] for s in A.SEEDS])
        lines.append(f"{arm:6s} " + " ".join(f"{np.median(grid[:, i]):5.2f} ({int((grid[:, i] >= .4).sum()):2d})" for i in range(len(STEPS))))
        lines.append("  highest read of any code at any checkpoint: " + f"{grid.max():.2f}")
        if arm in A.RANDOM:
            lines += [f"  seed {s:2d}: " + " ".join(f"{v:5.2f}" for v in row) for s, row in zip(A.SEEDS, grid)]
    out("course" + (f"_{only}" if only else ""), {f"{a} {s} {step}": v for (a, s, step), v in reads.items()}, lines)


if __name__ == "__main__":
    {"effect": effect, "graph": graph, "course": course}[sys.argv[1]](*sys.argv[2:3])
