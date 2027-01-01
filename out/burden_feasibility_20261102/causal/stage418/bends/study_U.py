"""Part U (RULES_U.md). Simulated people only.
  python study_U.py pack OUT.npz                 (lab PC) the codes at step 20,000, true values, graph -> one file
  python study_U.py run PACK DIR SHARD OF JOBS   the studies, (a) and (b); kept piece by piece
  python study_U.py graph PACK JOBS              20 graphs a network -> U_graph.json
  python study_U.py result PACK DIR              -> U_result.txt"""
import json
import os
import sys
from collections import Counter
from pathlib import Path

import numpy as np

S = Path(__file__).resolve().parent
C, D = S.parents[1], S.parents[2]
sys.path[:0] = [str(S), str(S.parent / "simn"), str(C / "stage303"), str(C / "stage96"), str(D), str(D.parents[1])]
SCANS, STUDIES, DRAWS = ("T1", "FLAIR"), 200, 10000
WORDS = {"none": "as drawn, match alone", "detail": "as drawn, own fine detail asked for (attempt 31)", "random": "turned up, random people", "alike": "turned up, look-alikes"}


def pack(out):
    sys.path[:0] = [str(C / f"stage{k}") for k in (413, 326, 302, 296, 278)]
    import wide413

    s4, keep = C / "stage413/codes", {}
    files = {**{f"none {s}": (s4 / f"old_512_{s}_course.npz") for s in (6, 7)}, **{f"detail {s}": S.parent / f"m31/still_{s}_course.npz" for s in (6, 7, 8)},
             **{f"random {s}": s4 / f"new_512_{s}_course.npz" for s in (6, 7, 8)}, **{f"alike {s}": s4 / f"alikeA_512_{s}_course.npz" for s in (6, 7, 8)},
             **{f"auto {f.name[4:-11]}": f for f in sorted(s4.glob("r34_autoencoder512*_course.npz"))}}
    for n, f in files.items():
        with np.load(f) as h:
            for v, t in enumerate(SCANS):
                keep[f"{n}|{t}"] = h["test_20000"][v].astype(np.float32)
    with np.load(C / "stage398/loud.npz") as z:
        keep |= {f"loudest 512|{t}": z[t][:, :512].astype(np.float32) for t in SCANS}
    names, own = wide413.truth()
    with np.load(wide413.OLD.format(6), allow_pickle=True) as b:
        z, adj = b["z_content"].astype(float), b["causal_adj"].astype(int)
    r2 = {k: wide413.read((x, own[:, [names.index("spot")]]))[0] for k, x in keep.items()}
    np.savez_compressed(out, z=z, own=own, adj=adj, names=np.array(names), r2=json.dumps(r2), **keep)
    print("PACKED", {k: round(v, 3) for k, v in r2.items()})


def load(file):
    with np.load(file) as d:
        d = {k: d[k] for k in d.files}
    names = d.pop("names").tolist()
    return d.pop("z"), d.pop("own"), d.pop("adj"), names, json.loads(str(d.pop("r2"))), d


def spot_only(own, t):
    """(b): the spot's own part raises exposure and outcome; the paper's exposure curve and noise, no table columns."""
    rng, index = np.random.default_rng([4180, t]), (own - own.mean()) / own.std()
    a = (rng.random(len(own)) < .1 + .8 / (1 + np.exp(-index))).astype(int)
    return dict(a=a, y=index + rng.standard_normal(len(own)) + a)


def block(x):
    """One number for a code's own size, as stage 302's effect302.block; no labels."""
    return x / np.sqrt((x.std(0) ** 2).mean())


def one(file, name, scan, t):
    """Estimate minus the true effect: (a) with the spot a cause, without it; (b)."""
    os.sched_setaffinity(0, range(os.cpu_count()))
    import cost303 as B
    from est418 import chosen
    from threadpoolctl import threadpool_limits

    z, own, _, names, _, codes = load(file)
    j, folds = names.index("spot"), B.folds_for(len(z))
    x = {"nothing": None, "true eight": z, "true seven": np.delete(z, j, 1)}[name] if name in ("nothing", "true eight", "true seven") else block(codes[f"{name}|{scan}"].astype(float))
    wide, both, alone, got = x.shape[1] if name.startswith("true") else 0, B.studies(z, t, j), spot_only(own[:, j], t), []
    with threadpool_limits(limits=1):
        for k in ("on", "off"):
            s = both[k]
            got.append(B.fit(s, None, folds, 3)[0] if x is None else chosen(s, np.c_[s["w"], x], folds, 3 + wide))
        y = own[:, [j]] if name == "true eight" else np.delete(own, j, 1) if name == "true seven" else x
        got.append(float(alone["y"][alone["a"] == 1].mean() - alone["y"][alone["a"] == 0].mean() - 1) if x is None else chosen(alone, y, folds, y.shape[1] if name.startswith("true") else 0))
    return got


def rows_of(codes):
    return [("nothing", "-"), ("true eight", "-"), ("true seven", "-"), *(tuple(k.split("|")) for k in codes)]


def run(file, out, shard, of, jobs):
    from joblib import Parallel, delayed

    out, todo = Path(out), []
    out.mkdir(parents=True, exist_ok=True)
    for i, (n, v) in enumerate(rows_of(load(file)[5])):
        if i % int(of) == int(shard) and not (out / f"{n}_{v}.npy".replace(" ", "_")).exists():
            todo.append((n, v))
    for n, v in todo:
        got = np.array(Parallel(n_jobs=int(jobs))(delayed(one)(file, n, v, t) for t in range(STUDIES)))
        if got.shape != (STUDIES, 3) or not np.isfinite(got).all():
            raise SystemExit("A CHECK FAILS: an estimate is not finite")
        f = out / f"{n}_{v}.npy".replace(" ", "_")
        np.save(out / f".{f.name}", got), os.replace(out / f".{f.name}", f)
        print(n, v, "bias with the spot a cause, without, spot-only:", got.mean(0).round(4).tolist(), flush=True)
    print("SHARD DONE", flush=True)


def network(job):
    """Stage 302's graph, on people drawn again with replacement after the first draw."""
    os.sched_setaffinity(0, range(os.cpu_count()))
    import warnings

    warnings.filterwarnings("ignore")
    from eval.causal.run_causal_recovery import evaluate_arrays

    n, v, k, x, z, adj, names = job
    at = np.random.default_rng([4181, k]).choice(len(z), 900, False)   # another 900 of the 1,000 people each time: nobody twice, so no one sits in fitted and held-out people at once
    r = evaluate_arrays(x[at], z[at], adj, alphas=(0.01,), holdout_readout=True, diagnostic_alpha=0.01, factor_names=names)
    g, truth, j = np.array(r["best"]["adjacency"]).astype(bool), np.array(r["true_skeleton"]).astype(bool), names.index("spot")
    wrong = g & ~truth
    return {"net": n, "view": v, "wrong at the spot": int(wrong[j].sum()), "wrong elsewhere": int(wrong.sum() // 2 - wrong[j].sum()), "true links": int((g & truth).sum() // 2),
            "f1": r["best"]["f1"], "links": [f"{names[a]}-{names[b]}" for a in range(len(names)) for b in range(a) if wrong[a, b]]}


def graph(file, jobs):
    from joblib import Parallel, delayed

    z, _, adj, names, _, codes = load(file)
    todo = [(*key.split("|"), k, block(x.astype(float)), z, adj, names) for key, x in codes.items() for k in range(10)] + [("true factors", "-", k, z, z, adj, names) for k in range(10)]
    got = Parallel(n_jobs=int(jobs))(delayed(network)(j) for j in todo)
    (S / "U_graph.json").write_text(json.dumps(got))
    print("GRAPHS DONE", len(got), flush=True)


def result(file, out):
    _, _, _, names, r2, codes = load(file)
    a = {(n, v): np.load(Path(out) / f"{n}_{v}.npy".replace(" ", "_")) for n, v in rows_of(codes)}
    pick = np.random.default_rng(302).integers(STUDIES, size=(DRAWS, STUDIES))
    f3 = lambda d: (float(d.mean()), *(float(x) for x in np.percentile(d[pick].mean(1), (2.5, 97.5))))
    show = lambda v: f"{v[0]:+.3f} [{v[1]:+.3f}, {v[2]:+.3f}]"
    miss = {k: x[:, 0] - x[:, 1] for k, x in a.items()}
    whole, only = miss["true seven", "-"], a["nothing", "-"][:, 2]
    lines = [f"missing-spot bias: nothing left out {show(f3(miss['true eight', '-']))}; the spot left out of the true factors {show(f3(whole))}; nothing adjusted {show(f3(miss['nothing', '-']))}",
             f"spot-only studies: nothing adjusted {show(f3(only))}; the true own part {show(f3(a['true eight', '-'][:, 2]))}", "", "network | scan | R2 of the spot's own part | (a) missing-spot bias | share left | bias with the spot a cause | (b) bias | share left | 1 - R2"]
    js, u1 = {}, []
    for (n, v), x in a.items():
        if v == "-":
            continue
        left, share = miss[n, v].mean() / whole.mean(), x[:, 2].mean() / only.mean()
        u1.append(abs(share - (1 - r2[f"{n}|{v}"])) <= .10)
        js[f"{n}|{v}"] = {"missing-spot bias": f3(miss[n, v]), "share left (a)": left, "bias": f3(x[:, 0]), "spot-only": f3(x[:, 2]), "share left (b)": share, "R2": r2[f"{n}|{v}"]}
        lines.append(f"{n} | {v} | {r2[f'{n}|{v}']:.3f} | {show(f3(miss[n, v]))} | {left:.2f} | {show(f3(x[:, 0]))} | {show(f3(x[:, 2]))} | {share:.2f} | {1 - r2[f'{n}|{v}']:.2f}{'' if u1[-1] else ' *'}")
    lines += ["", f"(u1) {'HOLDS' if all(u1) else 'FAILS'}: the share left is 1 - R2 within .10 for {sum(u1)} of {len(u1)} (* = not)"]
    partner = lambda n, s, v, q: np.mean([q[f"none {k}", v] for k in ((6, 7) if s == 8 else (s,))], 0) if n == "detail" else q[f"random {s}", v]
    alone = {k: x[:, 2] for k, x in a.items()}
    for n, w in (("detail", "attempt 31 against the match alone, as drawn"), ("alike", "look-alikes against random people, turned up")):
        good2, good4, wide = [], [], []
        for s in (6, 7, 8):
            for v in SCANS:
                p, q = partner(n, s, v, alone), partner(n, s, v, miss)
                less, fell = (p.mean() - alone[f"{n} {s}", v].mean()) / only.mean(), f3(q - miss[f"{n} {s}", v])
                good2.append(less >= .30)
                good4.append(fell[0] >= .30 * q.mean() and fell[1] > 0)
                wide.append(max(fell[0] - fell[1], fell[2] - fell[0]) > .02)
                lines.append(f"  {n} {s} {v}: (b) share left lower by {less:.2f}; (a) missing-spot bias {q.mean():+.3f} -> {miss[f'{n} {s}', v].mean():+.3f}, less by {show(fell)}, {fell[0] / q.mean():.0%} of it")
        three = lambda x: [all(x[2 * i:2 * i + 2]) for i in range(3)]
        lines += [f"(u2) {w}: {'THE STUDY GAINS' if all(good2) else 'NO GAIN SHOWN'} ({sum(three(good2))} of 3)", f"(u4) {w}: " + ("CAN'T TELL (an interval is wider than .02 on a side)" if any(wide) else f"{'THE STUDY GAINS' if all(good4) else 'NO GAIN SHOWN'} ({sum(three(good4))} of 3)")]
    rows = json.loads((S / "U_graph.json").read_text())
    mean = {n: {k: float(np.mean([r[k] for r in rows if r["net"] == n])) for k in ("wrong at the spot", "wrong elsewhere", "true links", "f1")} for n in dict.fromkeys(r["net"] for r in rows)}
    lines += ["", "graphs | wrong links at the spot | wrong links elsewhere | true links (of 7) | F1 | most frequent wrong links"]
    lines += [f"{n} ({sum(r['net'] == n for r in rows)}) | {m['wrong at the spot']:.2f} | {m['wrong elsewhere']:.2f} | {m['true links']:.2f} | {m['f1']:.2f} | " + ", ".join(f"{k} {c}" for k, c in Counter(x for r in rows if r["net"] == n for x in r["links"]).most_common(4)) for n, m in mean.items()]
    ok = []
    for s in (6, 7, 8):
        p = {k: np.mean([mean[f"none {q}"][k] for q in ((6, 7) if s == 8 else (s,))]) for k in mean["none 6"]}
        m = mean[f"detail {s}"]
        ok.append(m["wrong at the spot"] <= p["wrong at the spot"] / 3 and p["wrong at the spot"] > 0 and abs(m["true links"] - p["true links"]) < .5 and abs(m["wrong elsewhere"] - p["wrong elsewhere"]) < .5)
    lines.append(f"(u3) {'HOLDS' if all(ok) else 'FAILS'} ({sum(ok)} of 3)")
    (S / "U_result.json").write_text(json.dumps({"rows": js, "graphs": mean}, indent=1))
    (S / "U_result.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines) + "\nPART U DONE", flush=True)


if __name__ == "__main__":
    import study_U   # workers load these functions by name

    getattr(study_U, sys.argv[1])(*sys.argv[2:])
