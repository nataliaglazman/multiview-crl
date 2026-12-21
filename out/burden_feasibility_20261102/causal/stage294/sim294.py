"""Stage 294, null check N (rules in causal/stage294/NOTES.md, written 21 Dec before this code or any result): does rule
A read "layout" where all of R's lead is layout, and "content" where all of it is content A lacks, at this stage's
numbers of people and features?

    python sim294.py pilot OUT.json --kind L --values 1 2      # one draw per value (c_A for L, q for C)
    python sim294.py run OUT.json --kind L --c-a 2 --draws 0 1  # the draws (q for C)
    python sim294.py summary sim.json --pilot P1.json ... --parts L1.json ... C1.json ...

Stage 281's generator (sim281.world: 1,552 people, the first 1,121 "trained"; 25 shared factors and 25 of each view's
own; every code, seed and view a 512-unit draw of tanh features at gain 1.5 plus unit noise .3), its FreeSurfer-like
features (254 whole-like up to share .8, 254 own-like up to .4, on 982 people with 272 held out) and its reader, with:
  L (layout worlds): ae512's codes also take K_A = 5 factors of their own per view at input scale c_A; no feature uses
    them. So all of R's lead is layout.
  C (content worlds): R's codes also take K_R = 3 factors of their own (scale 1, the same in both views), which A lacks,
    and each feature takes a share q of its signal from them. So all of R's lead is content A lacks.
  0: sim281.world exactly (a test checks it).
Each world is read as the real codes: S cross-fitted from A to R (core294.build_parts), the reads of R, A and S
(core281.read_group, the wide grid), L, d and its interval, the seeds' d, rule A's reading. Everything here is made up;
no ADNI file is read.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np

import core281 as C1
import core294 as C
import sim281 as S1

N, N_TRAIN, LATENT, OWN, UNITS, UNIT_NOISE = S1.N, S1.N_TRAIN, S1.LATENT, S1.OWN, S1.UNITS, S1.UNIT_NOISE
K_A, K_R, SCALE_R = 5, 3, 1.0
SEED0 = {"L": 294000, "C": 294500, "pilot_L": 294900, "pilot_C": 294910}
DRAWS = 10


def world(seed, kind, c_a=None):
    """The people's shared factors, R's own factors (used in C) and every code, as adni_anchors.representations'
    tuples under the real codes' names (Rstop_s*, ae512_s*)."""
    rng = np.random.default_rng(seed)
    z = rng.standard_normal((N, LATENT))
    own = [rng.standard_normal((N, OWN)) for _ in C.VIEWS]
    ex = np.random.default_rng([294, seed])
    extra_a = [ex.standard_normal((N, K_A)) for _ in C.VIEWS]
    x_r = ex.standard_normal((N, K_R))
    reps = {}
    for arm, prefix in (("R", "Rstop"), ("A", "ae512")):
        for s in C.SEEDS:
            views = []
            for v in range(len(C.VIEWS)):
                blocks = [z, own[v]]
                if kind == "L" and arm == "A":
                    blocks.append(c_a * extra_a[v])
                if kind == "C" and arm == "R":
                    blocks.append(SCALE_R * x_r)
                h = np.column_stack(blocks)
                w = rng.standard_normal((h.shape[1], UNITS)) / np.sqrt(h.shape[1])
                b = rng.standard_normal(UNITS)
                views.append(np.tanh(h @ w * 1.5 + b) + UNIT_NOISE * rng.standard_normal((N, UNITS)))
            x = np.stack(views).astype(np.float32)
            reps[f"{prefix}_s{s}"] = ("code", UNITS, None, x[:, :N_TRAIN], x[:, N_TRAIN:])
    return rng, z, x_r, reps


def direction(rng, f, m):
    """m standardized mildly curved directions of the factors f (sim281.make_labels' form)."""
    c1 = rng.standard_normal((f.shape[1], m))
    c2 = rng.standard_normal((f.shape[1], m))
    c1, c2 = c1 / np.linalg.norm(c1, axis=0), c2 / np.linalg.norm(c2, axis=0)
    g = f @ c1 + 0.5 * ((f @ c2) ** 2 - 1)
    return (g - g.mean(0)) / g.std(0)


def make_labels_c(rng, z, x, m, top, q):
    """sim281.make_labels with a share q of each feature's signal from R's own factors x."""
    s = rng.uniform(0, top, m)
    g = np.sqrt(1 - q) * direction(rng, z, m) + np.sqrt(q) * direction(rng, x, m)
    g = (g - g.mean(0)) / g.std(0)
    return np.sqrt(s) * g + np.sqrt(1 - s) * rng.standard_normal(g.shape), s


def features(rng, z, x_r, kind, q):
    people, held, m_whole, m_own = S1.FS
    if kind == "C":
        y_w, _ = make_labels_c(rng, z, x_r, m_whole, S1.SIGNAL["whole"], q)
        y_o, _ = make_labels_c(rng, z, x_r, m_own, S1.SIGNAL["own"], q)
    else:
        y_w, _ = S1.make_labels(rng, z, m_whole, S1.SIGNAL["whole"])
        y_o, _ = S1.make_labels(rng, z, m_own, S1.SIGNAL["own"])
    rows = S1.pick_rows(rng, people, held)
    return rows, np.column_stack([y_w, y_o])[rows]


def one_draw(seed, kind, c_a=None, q=None, predict=None):
    t0 = time.time()
    predict = predict or C1.predict_k("wide")
    rng, z, x_r, reps = world(seed, kind, c_a)
    rows, y = features(rng, z, x_r, kind, q)
    parts, rec = C.build_parts(reps, N_TRAIN, with_extra=False, with_control=False)
    reps.update(parts)
    res = C1.read_group(reps, rows, N_TRAIN, y, predict, labels=C.labs("R") + C.labs("A") + C.labs("S"),
                        boot_seed=C1.BOOT_SEED_FS)
    r = C.rule_a({c: C.m_of([res], c) for c in ("R", "A", "S")})
    out = {"seed": seed, "kind": kind, "c_a": c_a, "q": q, **r, "folds_ok": rec["folds_ok"], "gate_p": rec["gate_p"],
           "S_r2_held": {k: v["r2_held"] for k, v in rec["S"].items()}, "seconds": round(time.time() - t0, 1)}
    print(f"{kind} seed {seed} (c_A {c_a}, q {q}): M R {r['M']['R']:.4f} A {r['M']['A']:.4f} S {r['M']['S']:.4f}; "
          f"L {r['L']:+.4f} [{r['L_ci'][0]:+.4f}, {r['L_ci'][1]:+.4f}]; d {r['d']:+.4f} [{r['d_ci'][0]:+.4f}, "
          f"{r['d_ci'][1]:+.4f}]; seeds {[round(x, 4) for x in r['d_seeds']]}; {r['reading']}; "
          f"{out['seconds']:.0f} s", flush=True)
    return out


def save(path, report):
    Path(path).write_text(json.dumps(report, indent=1))


def pilot(path, kind, values):
    """One draw per value (c_A for L, q for C), each on its own world seed (the grid's index)."""
    grid = C.C_A_GRID if kind == "L" else C.Q_GRID
    report = {"kind": kind, "draws": []}
    for x in values:
        i = list(grid).index(x)
        args = {"c_a": x} if kind == "L" else {"q": x}
        report["draws"].append(one_draw(SEED0[f"pilot_{kind}"] + i, kind, **args))
        save(path, report)
    print("DONE", path, flush=True)


def run(path, kind, draws, c_a=None, q=None):
    report = {"kind": kind, "c_a": c_a, "q": q, "draws": []}
    for d in draws:
        rec = one_draw(SEED0[kind] + d, kind, c_a=c_a, q=q)
        rec["draw"] = d
        report["draws"].append(rec)
        save(path, report)
    print("DONE", path, flush=True)


def pilot_summary(pilot_paths):
    by = {"L": [], "C": []}
    for p in pilot_paths:
        d = json.loads(Path(p).read_text())
        by[d["kind"]] += d["draws"]
    out = {}
    for kind, key, grid in (("L", "c_a", C.C_A_GRID), ("C", "q", C.Q_GRID)):
        got = {r[key]: r["L"] for r in by[kind]}
        assert sorted(got) == sorted(grid), (kind, sorted(got))
        value, within = C.pilot_choice(list(grid), [got[x] for x in grid])
        out[kind] = {"leads": {str(x): got[x] for x in grid}, "chosen": value, "within": within}
    return out


def stats(values):
    v = np.asarray([x for x in values if x is not None], dtype=float)
    return {"median": float(np.median(v)), "min": float(v.min()), "max": float(v.max()), "n": int(len(v))}


def summary(path, pilot_paths, parts):
    chosen = pilot_summary(pilot_paths)
    by = {"L": [], "C": []}
    for p in parts:
        d = json.loads(Path(p).read_text())
        by[d["kind"]] += d["draws"]
    out = {"pilot": chosen, "draws": {}}
    for kind, own, key in (("L", C.LAYOUT, "c_a"), ("C", C.CONTENT, "q")):
        draws = sorted(by[kind], key=lambda r: r["draw"])
        assert [r["draw"] for r in draws] == list(range(DRAWS)), (kind, [r["draw"] for r in draws])
        assert all(r[key] == chosen[kind]["chosen"] for r in draws), kind
        readings = [r["reading"] for r in draws]
        out["draws"][kind] = len(draws)
        out[kind] = {key: chosen[kind]["chosen"], "readings": {w: readings.count(w) for w in sorted(set(readings))},
                     **C.null_passes(readings, own), "L": stats([r["L"] for r in draws]),
                     "d": stats([r["d"] for r in draws]), "phi": stats([r["phi"] for r in draws]),
                     "d_values": [r["d"] for r in draws], "phi_values": [r["phi"] for r in draws],
                     "S_r2_held": stats([x for r in draws for x in r["S_r2_held"].values()])}
    out["readable"] = bool(out["L"]["passes"] and out["C"]["passes"])
    save(path, out)
    print(f"c_A {chosen['L']['chosen']} (within {chosen['L']['within']}), q {chosen['C']['chosen']} (within "
          f"{chosen['C']['within']}); L worlds: {out['L']['right']} of {out['L']['of']} layout, {out['L']['wrong']} "
          f"content (passes {out['L']['passes']}); C worlds: {out['C']['right']} of {out['C']['of']} content, "
          f"{out['C']['wrong']} layout (passes {out['C']['passes']}); readable {out['readable']}", flush=True)
    return out


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    a1 = sub.add_parser("pilot")
    a1.add_argument("out")
    a1.add_argument("--kind", choices=("L", "C"), required=True)
    a1.add_argument("--values", type=float, nargs="+", required=True)
    a2 = sub.add_parser("run")
    a2.add_argument("out")
    a2.add_argument("--kind", choices=("L", "C"), required=True)
    a2.add_argument("--c-a", type=float)
    a2.add_argument("--q", type=float)
    a2.add_argument("--draws", type=int, nargs="+", required=True)
    a3 = sub.add_parser("summary")
    a3.add_argument("out")
    a3.add_argument("--pilot", nargs="+", required=True)
    a3.add_argument("--parts", nargs="+", required=True)
    a = p.parse_args()
    if a.cmd == "pilot":
        pilot(a.out, a.kind, a.values)
    elif a.cmd == "run":
        if (a.kind == "L") != (a.c_a is not None) or (a.kind == "C") != (a.q is not None):
            raise SystemExit("L takes --c-a, C takes --q")
        run(a.out, a.kind, a.draws, c_a=a.c_a, q=a.q)
    else:
        summary(a.out, a.pilot, a.parts)


if __name__ == "__main__":
    main()
