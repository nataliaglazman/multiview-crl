"""Attempt 30 (RULES_attempt30.md, RULES_attempt30_reading.md).   bash ../stage418/m26/py26.sh score30.py codes | read"""
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

S = Path(__file__).resolve().parent
C, D = S.parent, S.parents[1]
sys.path.insert(0, str(C / "stage267"))
if sys.argv[1] == "codes":
    import warm

    assert Path(warm.__file__).parent.name == "stage267"
sys.path[:0] = [str(C / f"stage{k}") for k in (277, 413, 398, 302, 296, 414, 326)] + [str(C / "stage418/law"), str(C / "stage418/price")]
import wide413 as W  # noqa: E402

ARMS, SCANS, STEPS = {"A": ("_quiet398", "new", "turned up", .12), "B": ("", "old", "as drawn", .0)}, ("T1", "FLAIR"), range(2000, 20001, 2000)
name = lambda a, s: f"ssl_aeenc_scanonly_t104_causal_nofield_fixedpos_s302a{ARMS[a][0]}_alike413_nb31_codebatch_predict0_c512_20k_s{s}"
done = lambda a, s: (D / "logs" / f"{name(a, s)}.log").exists() and (D / "logs" / f"{name(a, s)}.log").read_text().strip().endswith("DONE")


def codes():
    import score398 as P
    for a in ARMS:
        for s in (6, 7, 8):
            if done(a, s):
                P.codes_of(D / "runs" / name(a, s), S / f"codes/alike{a}_512_{s}.npz"), P.course(D / "runs" / name(a, s), S / f"codes/alike{a}_512_{s}_course.npz")
                print("codes of", a, s, flush=True)


def one(job):
    import os
    os.sched_setaffinity(0, range(os.cpu_count()))
    sys.path.insert(0, str(C / "stage418/m26"))
    if job[0] == "match":
        import score26b
        return score26b.one(("step", job[1]))
    return W.read(job[1:])


def read():
    import law418
    import price418

    names, own = W.truth()
    i, was = names.index("spot"), json.loads((S / "scores.json").read_text())["runs"]
    past_law, past_price = (json.loads((C / f"stage418/{q}").read_text()) for q in ("law/sim.json", "price/sim.json"))
    file = S / "cache30.json"
    cache, jobs, lines, js = json.loads(file.read_text()) if file.exists() else {}, {}, [], {}
    have = [(a, s) for a in ARMS for s in (6, 7, 8) if (S / f"codes/alike{a}_512_{s}_course.npz").exists()]
    law = {}
    for a, s in have:
        with np.load(S / f"codes/alike{a}_512_{s}_course.npz") as h:
            for q in STEPS:
                jobs[f"{a} {s} match {q}"] = "match", h[f"test_{q}"]
                for v, t in enumerate(SCANS):
                    jobs[f"{a} {s} {q} {t}"] = "r", h[f"test_{q}"][v], own if q == 20000 else own[:, [i]]
            law[a, s] = {q: law418.told(f"{a} {s} step {q}", h[f"train_{q}"], h[f"test_{q}"]) for q in (2000, 20000)}
    with ProcessPoolExecutor(6) as pool:
        for k, v in {k: pool.submit(one, j) for k, j in jobs.items() if k not in cache}.items():
            cache[k] = [float(x) for x in v.result()]
            file.write_text(json.dumps(cache))
    said = price_readings(own)
    for a, s in have:
        kind, word = ARMS[a][1], ARMS[a][2]
        old = was[f"{word}, 512 numbers, seed {s}"] if f"{word}, 512 numbers, seed {s}" in was else None
        last = np.array([cache[f"{a} {s} 20000 {t}"] for t in SCANS])
        spot = last[:, i]
        lines += [f"{a} ({word}, look-alike batches), seed {s}", *(f"  {t}: " + " ".join(f"{n} {x:.2f}" for n, x in zip(names, last[v])) for v, t in enumerate(SCANS))]
        get = lambda q: [cache[f"{a} {s} {q} {t}"][i if q == 20000 else 0] for t in SCANS]
        for q in STEPS:
            m, o = cache[f"{a} {s} match {q}"], ([old[f"step {q}"][t][i] for t in SCANS] if old and f"step {q}" in old else None)
            lines.append(f"  step {q:>6,}: spot T1 {get(q)[0]:.2f} FLAIR {get(q)[1]:.2f}" + (f" (random batches {o[0]:.2f}, {o[1]:.2f})" if o else "") + f"; held-out loss {m[0]:.4f}, right of 32 {m[1]:.4f}, of 1,000 {m[2]:.3f}")
        js[f"{a} {s}"] = {"holds": bool(spot.min() >= W.BAR)}
        lines.append(f"  RULE 1, this seed: {'at least .40 from both' if spot.min() >= W.BAR else 'below .40: the arm stops' if s == 6 else 'below .40'} ({spot[0]:.3f}, {spot[1]:.3f})")
        if old:
            before = np.array([old["reads"][t] for t in SCANS])
            fall = (before - last).mean(0)
            gain = float(spot.min() - before[:, i].min())
            bad = [f"{names[j]} {fall[j]:.3f}" for j in range(8) if j != i and fall[j] > .05]
            lines += [f"  RULE 2, this seed (described while one seed): weaker scan {spot.min():.3f} against {before[:, i].min():.3f} with random batches: {gain:+.3f} ({'at least .10 above' if gain >= .10 else 'not .10 above'})", f"  RULE 4: falls by more than .05: {', '.join(bad) or 'none'}; all falls " + " ".join(f"{names[j]} {fall[j]:+.3f}" for j in range(8) if j != i)]
            js[f"{a} {s}"] |= {"gain": gain, "falls": fall.tolist()}
        p = f"{word.replace('as drawn', 'as drawn')}, 512, seed {s}, step "
        if p + "20000" in past_law:
            d = [past_law[f"{p}{q}"]["crossing"] - law[a, s][q]["crossing"] for q in (2000, 20000)]
            lines.append(f"  directions run out at {law[a, s][2000]['crossing']:.3f} (step 2,000), {law[a, s][20000]['crossing']:.3f} (20,000); with random batches {past_law[p + '2000']['crossing']:.3f}, {past_law[p + '20000']['crossing']:.3f}; lower by {d[0]:.3f}, {d[1]:.3f}; level of the law {law[a, s][20000]['level_of_the_law']:.3f} against {past_law[p + '20000']['level_of_the_law']:.3f}")
            js[f"{a} {s}"]["lower by"] = d[1]
        with np.load(S / f"codes/alike{a}_512_{s}_course.npz") as h:
            for q in (2000, 20000):
                r = price418.priced(*(price418.standard(h[f"train_{q}"][v], h[f"test_{q}"][v]) for v in range(2)), *said[kind], own, False)[0][:, 0]
                o = past_price.get(f"{kind} {s} {q}")
                lines.append(f"  price x 1000 at step {q}: " + " ".join(f"{n} {1000 * x:.2f}" for n, x in zip(names, r)) + (f"; spot with random batches {1000 * o['price'][i]:.2f}" if o else ""))
    first = [js.get(f"{a} 6", {}).get("lower by") for a in ARMS]
    if None not in first:
        lines.append(f"RULE 3: {'HOLDS' if min(first) >= .10 else 'FAILS'}: lower by {first[0]:.3f} (A), {first[1]:.3f} (B); .10 needed in both")
    js["reads"] = cache
    (S / "scores30.json").write_text(json.dumps(js, indent=1))
    (S / "read30.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines) + "\nREAD DONE", flush=True)


def price_readings(own):
    """price418.sim's straight-line readers for both kinds of scans, made once and kept (simulated people)."""
    out, file = {}, S / "codes/price_readings.npz"
    if not file.exists():
        import causal_bundle
        import price418
        import torch

        truth = D / "bank_causal_nofield_fixedpos_s302a"
        z = np.load(truth / "train_zc.npy").astype(np.float64)
        mine = np.insert(np.asarray(causal_bundle.own_noise(z, str(truth), [0, 1, 2, 5, 6, 7, 8]), float), 3, z[:, 3], 1)
        for kind, bank in (("new", str(truth) + "_quiet398"), ("old", str(truth))):
            for v in ("t1_04", "flair"):
                a, b = (np.asarray(np.load(f"{bank}/{s}_{v}.npy"), np.float32).reshape(k, -1) for s, k in (("train", 2000), ("test", 1000)))
                on = a.std(0) > 0
                a, b = torch.from_numpy(a[:, on]), torch.from_numpy(b[:, on])
                m = a.mean(0)
                a, b = a - m, b - m
                lam, w = torch.linalg.eigh((a @ a.T).double())
                lam, w = lam.flip(0)[:512], w.flip(1)[:, :512]
                x, new = (w * lam.sqrt()).numpy(), ((b @ a.T).double() @ (w / lam.sqrt())).numpy()
                out[f"{kind}_{v}"] = np.column_stack([price418.ridge(x, mine[:, j], new) for j in range(8)])
        np.savez(file, **out)
    with np.load(file) as d:
        return {k: (d[f"{k}_t1_04"], d[f"{k}_flair"]) for k in ("new", "old")}


if __name__ == "__main__":
    {"codes": codes, "read": read}[sys.argv[1]]()
