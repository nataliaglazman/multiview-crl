"""Stage 398's reading of the simulated brains (rules: RULES.md), by stage 302's own functions (bundle302.py, tally.one).

    python causal/stage398/score398.py bundles | read [--workers 5]        (repo root, env398.sh; bundles wants the card)
    ... --dry RUN_FOLDER DIR      the codes of one rehearsal run, on the processor
"""
import argparse
import json
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

S = Path(__file__).resolve().parent
D, ROOT, S302 = S.parents[1], S.parents[3], S.parent / "stage302"
sys.path[:0] = [str(S302), str(S.parent / "stage278"), str(S.parent / "stage188")]
NAME = "ssl_aeenc_scanonly_t104_causal_nofield_fixedpos_s302a{}_nb1999_codebatch_predict0_c11_20k_s{}"
SEEDS, KINDS = range(6, 11), {"new": "_quiet398", "old": ""}
KEYS = (("T1", "emb_view1"), ("FLAIR", "emb_view2"))


def make(run, out, *more):
    if not out.exists():
        out.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run([sys.executable, str(S302 / "bundle302.py"), str(run.relative_to(ROOT)), str(out), *more], check=True, cwd=ROOT)


def codes_of(run, out, device=None):
    """The codes of all training people and of the 1,000 new ones, unmoved scans, last checkpoint."""
    if out.exists():
        return
    import bundle277
    import warm
    device = device or warm.pick_device()
    report, model, pool, residual, _ = bundle277.load(run, device)
    np.savez(out, **{s: np.stack(warm.features(model, warm.Bank(str(ROOT / report["args"]["bank"]), s, "t1_04", n), device, pool=pool)["code"]).astype(np.float32) for s, n in (("train", 2000), ("test", 1000))})


def course(run, out, steps=range(2000, 20001, 2000), device=None):
    """The codes of the training people and the new ones at every kept checkpoint."""
    if out.exists():
        return
    import bundle277
    import torch
    import warm
    device = device or warm.pick_device()
    report, model, pool, residual, _ = bundle277.load(run, device)
    bank, codes = {s: warm.Bank(str(ROOT / report["args"]["bank"]), s, "t1_04", n) for s, n in (("train", 2000), ("test", 1000))}, {}
    for step in steps:
        state = torch.load(run / f"model_{step:05d}.pt", map_location="cpu")
        model.load_state_dict(state["model"]), pool.load_state_dict(state["pool"])
        for s in bank:
            codes[f"{s}_{step}"] = np.stack(warm.features(model, bank[s], device, pool=pool)["code"]).astype(np.float32)
    np.savez(out, **codes)


def bundles():
    sys.path.insert(0, str(S.parent / "stage277"))
    sys.path.insert(0, str(S.parent / "stage267"))
    for s in SEEDS:
        run = D / "runs" / NAME.format(KINDS["new"], s)
        make(run, S / "bundles" / f"new_{s}.npz"), make(run, S / "bundles" / f"floor_{s}.npz", "--untrained")
        for k, tag in KINDS.items():
            codes_of(D / "runs" / NAME.format(tag, s), S / "bundles" / f"codes_{k}_{s}.npz")
        course(run, S / "bundles" / f"course_{s}.npz")


def at_step(job):
    """One run at one checkpoint: the spot's own part in new people (the lower scan) and the matching in training and new people."""
    import tally as T
    from threadpoolctl import threadpool_limits
    path, step, bundle = job
    with np.load(path) as z, np.load(bundle, allow_pickle=True) as b, threadpool_limits(limits=1):
        i = json.loads(str(b["meta"]))["content_factor_names"].index("spot")
        test, own = z[f"test_{step}"].astype(float), b["z_own"].astype(float)
        return {"spot": float(min(T.read_view(t, own)["r2"][i] for t in test)), **matching(z[f"train_{step}"], z[f"test_{step}"])}


def matching(train, test):
    """The two scans' codes: agreement per unit and InfoNCE with the right partner of 32, in training people and in new ones (unmoved scans)."""
    import memorisation as M
    train, test = train.astype(float), test.astype(float)
    both = [M.standardized(train[v], test[v]) for v in range(2)]
    a, b = M.cross_view(np.stack([p[0] for p in both]), np.stack([p[1] for p in both]))
    def nce(x, rng=np.random.default_rng(398)):
        loss, right = [], []
        for _ in range(20):
            for g in rng.permutation(x.shape[1])[:x.shape[1] // 32 * 32].reshape(-1, 32):
                z = x[:, g]
                z = (z - z.mean(1, keepdims=True)) / (z.std(1, keepdims=True) + 1e-6)
                z /= np.linalg.norm(z, axis=2, keepdims=True)
                sim = z[0] @ z[1].T / .1
                for m in (sim, sim.T):
                    loss.append((np.log(np.exp(m - m.max(1, keepdims=True)).sum(1)) + m.max(1) - np.diag(m)).mean()), right.append((m.argmax(1) == np.arange(32)).mean())
        return float(np.mean(loss)), float(np.mean(right))
    (l0, r0), (l1, r1) = nce(train), nce(test)
    return {"agreement, training people": a, "agreement, new people": b, "loss, training people": l0, "held-out loss": l1, "right of 32, training people": r0, "right of 32, new people": r1}


def of(path):
    with np.load(path) as z:
        return matching(z["train"], z["test"])


def read(workers):
    import test302 as R
    import tally as T
    S6 = R.S6
    jobs = [(f"{k}_{s}", k, str((S / "bundles" / f"{k}_{s}.npz").relative_to(ROOT))) for k in ("new", "floor") for s in SEEDS]
    jobs += [(f"old_{s}", "old", str((S302 / "bundles" / f"{NAME.format('', s)}.npz").relative_to(ROOT))) for s in SEEDS]
    with ProcessPoolExecutor(workers) as pool:
        rows = dict(pool.map(T.one, jobs))
        steps = range(2000, 20001, 2000)
        curve = dict(zip([(s, t) for s in SEEDS for t in steps], pool.map(at_step, [(S / "bundles" / f"course_{s}.npz", t, S / "bundles" / f"new_{s}.npz") for s in SEEDS for t in steps])))
    names = rows["new_6"]["names"]
    group = lambda k: [rows[f"{k}_{s}"] for s in SEEDS]
    past = json.loads((S302 / "run/scores_wr.json").read_text())["rows"]
    again = max(abs(x - y) for s in SEEDS for v, _ in KEYS for x, y in zip(rows[f"old_{s}"][v]["r2"], past[f"wr_s{s}"][v]["r2"]))
    logs = {s: (D / "logs" / f"{NAME.format(KINDS['new'], s)}.log").read_text() for s in SEEDS}
    loss, args = [S6.losses(t) for t in logs.values()], lambda k, s: json.loads((D / "runs" / NAME.format(KINDS[k], s) / "report.json").read_text())["args"]
    differ = {k for s in SEEDS for k in args("new", s) | args("old", s) if args("new", s).get(k) != args("old", s).get(k)}
    held = {k: S6.held_count(group(k), names, "spot") for k in ("new", "floor", "old")}
    gates = {"stage 302's readings of the five old codes again": [again <= 1e-6, again], "untrained networks hold the spot in none": [held["floor"] == 0, held["floor"]],
             "every run ends in DONE after step 20,000": [all(map(S6.finished, logs.values())), len(logs)], "loss at least halved from step 50": [all(x and y is not None and y <= .5 * x for x, y in loss), loss],
             "arguments": [differ <= {"bank", "out"}, sorted(differ)]}
    n = held["new"]
    word = "comes back" if n >= 3 else "in some runs" if n else "doesn't come back"
    out = {"gates": gates, "held of 5": held, "word": word if all(g[0] for g in gates.values()) else "A CHECK FAILS: NOTHING IS READ", "own parts": {k: S6.describe(group(k), names) for k in held},
           "matching": {k: {s: of(S / "bundles" / f"codes_{k}_{s}.npz") for s in SEEDS} for k in KINDS}}
    out["over training"] = {t: {q: [curve[s, t][q] for s in SEEDS] for q in curve[6, t]} for t in steps}
    (S / "scores.json").write_text(json.dumps({"rows": rows, "report": out}, indent=1) + "\n")
    lines = [f"check, {k}: {'passes' if v[0] else 'FAILS'} ({v[1]})" for k, v in gates.items()] + [f"THE ANSWER: the spot is held in {n} of 5: {out['word']}; as scanned (stage 302, same seeds) {held['old']} of 5"]
    lines += [f"{k:5s} the lower scan, median (codes holding): " + ", ".join(f"{x} {v[x]['median']:.2f} ({v[x]['held']})" for x in names) + "; the spot, each: " + " ".join(f"{r:.2f}" for r in v["spot"]["reads"]) for k, v in out["own parts"].items()]
    lines += [f"{k:5s} " + ", ".join(f"{q} {np.median([m[q] for m in v.values()]):.3f}" for q in v[6]) for k, v in out["matching"].items()]
    lines += [f"step {t}: the spot " + " ".join(f"{v:.2f}" for v in o["spot"]) + "; medians: " + ", ".join(f"{q} {np.median(v):.3f}" for q, v in o.items() if q != "spot") for t, o in out["over training"].items()]
    (S / "read.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=("bundles", "read", "dry"))
    p.add_argument("rest", nargs="*", type=Path)
    p.add_argument("--workers", type=int, default=5)
    a = p.parse_args()
    if a.cmd == "dry":
        sys.path[:0] = [str(S.parent / "stage267"), str(S.parent / "stage277")]
        run, out = a.rest[0].absolute(), a.rest[1]
        make(run, out / "new_6.npz"), make(run, out / "floor_6.npz", "--untrained"), codes_of(run, out / "codes.npz")
        import tally as T
        for k in ("new", "floor"):
            with np.load(out / f"{k}_6.npz", allow_pickle=True) as b:
                names, own = json.loads(str(b["meta"]))["content_factor_names"], b["z_own"].astype(float)
                print(k, {v: dict(zip(names, np.round(T.read_view(b[key].astype(float), own)["r2"], 2).tolist())) for v, key in KEYS})
        print(of(out / "codes.npz"))
        course(run, out / "course.npz", (10, 20))
        print({t: at_step((out / "course.npz", t, out / "new_6.npz")) for t in (10, 20)})
    else:
        bundles() if a.cmd == "bundles" else read(a.workers)
