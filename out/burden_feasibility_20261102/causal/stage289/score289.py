"""Stage 289 (rules in causal/stage289/NOTES.md, written 21 Dec 2026 before this code or any result): is R_stop's lead
over ae512 (stage 287: G_R +.129) the same content, bent? No training.

    python score289.py score OUT_DIR --adni DIR --bank2 DIR                     # cluster
    python score289.py rules --score score.json --sim sim.json [--out DIR]     # PC

score (cluster, CPU): stage 287's codes (stage 272's R_stop at its stops, stage 175's ae512), R_stop's top 20 as
targets, the real leads (stage 287's pairs, recomputed with both readers), each R_stop seed's bent copy at every
strength (stage 249's flow on its top 20) and its lead, what the bend alone costs, what reads around it, the bend's
directions and a second set of flows at the strengths either side of gamma*. Writes OUT_DIR/score.json: aggregates
only (no subject ID).

rules (PC): the gates, rule B, the reading and the described tables (rules.txt, rules.json), and the figure (bend.png,
with a CSV twin).

Run with PYTHONPATH=<stage289>:<stage287>:<stage281>:<stage260>:<stage251>:<stage187>:<stage208>:<stage90>:<stage root>:
shim:.:<stage222> on the cluster, and PYTHONPATH=<stage289>:<stage287>:<stage222> on the PC.
"""

import argparse
import csv
import json
import re
import time
from pathlib import Path

import numpy as np

import core287 as C
import core289 as CB
import seed_stability as S

R_LABS = [f"Rstop_s{s}" for s in C.SEEDS]
A_LABS = [f"ae512_s{s}" for s in C.SEEDS]
STOPS = {42: 8000, 1: 16000, 2: 8000}  # stage 272's stopping points (gate T)
GATE_R, GATE_TOL = 0.968716, 0.002
REAL_287 = {"kernel": 0.12865382240155476, "linear": 0.13207632056361174}  # stage 287's G_R on the new people
GATE_Z, GATE_F = 1e-10, 1e-8
ID_PATTERN = re.compile(r"[0-9]{3}_S_[0-9]{3,5}")
WHERE = ("new", "all")


# --- the scorer (cluster) ------------------------------------------------------------------------------------------


def predictors_of(codes, train, gammas, key_extra=(), draw=0, around=True):
    """The bent copies of each R_stop seed (every view) at these strengths, and (if around) each seed's code outside
    its top 20 and its top 20 alone. Returns (predictors, plan, worst err of gate F, worst |B - z| at gamma 0, shares)."""
    preds, plan, err_f, err_z, share = {}, {}, 0.0, 0.0, {}
    for si, lab in enumerate(R_LABS):
        for v in range(len(C.VIEWS)):
            z, _, _, share[f"{lab}|{C.VIEWS[v]}"] = CB.components(codes[lab][v], train)
            b0, e0, _ = CB.bend(codes[lab][v], train, 0.0, (si, v, *key_extra))
            err_z, err_f = max(err_z, float(np.max(np.abs(b0 - z)))), max(err_f, e0)
        for g in gammas:
            views = []
            for v in range(len(C.VIEWS)):
                b, e, _ = CB.bend(codes[lab][v], train, g, (si, v, *key_extra))
                err_f = max(err_f, e)
                views.append(b)
            bl = CB.bent_label(g, lab, draw)
            preds[bl] = np.stack(views)
            plan[bl] = list(R_LABS) if draw == 0 else [t for t in R_LABS if t != lab]
        if around:
            parts = [CB.split(codes[lab][v], train) for v in range(len(C.VIEWS))]
            for name, i in (("rest", 0), ("top", 1)):
                preds[f"{name}|{lab}"] = np.stack([p[i] for p in parts])
                plan[f"{name}|{lab}"] = [t for t in R_LABS if t != lab]
    return preds, plan, err_f, err_z, share


def around_medians(means):
    return {name: float(np.median([means[(f"{name}|{j}", i)] for j in R_LABS for i in R_LABS if i != j]))
            for name in ("rest", "top")}


def score(out_dir, a):
    import score287 as P287  # its loader: stage 281's code paths through stage 187's adni_anchors

    t0 = time.time()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    full, ids, meta = P287.load(a)
    n_train, n = len(ids[0]), len(ids[0]) + len(ids[1])
    train, new, rows = np.arange(n_train), np.arange(n_train, n), np.arange(n)
    folds = S.fold_list(n)
    codes = {lab: full[lab] for lab in R_LABS + A_LABS}
    del full
    out = {"subjects": meta["subjects"], "steps": meta["steps"], "stage272_stops": meta["stage272_stops"],
           "units": {lab: int(c.shape[2]) for lab, c in codes.items()}, "gammas": list(CB.GAMMAS)}
    print(f"codes {sorted(codes)}; {meta['subjects']}; steps {meta['steps']}", flush=True)
    tgts = C.targets({lab: codes[lab] for lab in R_LABS}, train, CB.K)
    bent, bent_plan, err_f, err_z, share = predictors_of(codes, train, CB.GAMMAS[1:])
    predictors = dict(codes)
    predictors.update(bent)
    plan = {p: [t for t in R_LABS if t != p] for p in R_LABS}
    plan.update({p: list(R_LABS) for p in A_LABS})
    plan.update(bent_plan)
    out.update(gate_z=err_z, gate_f=err_f, share_top20=share)
    print(f"bent copies built: gate Z {err_z:.2e}, gate F {err_f:.2e}; {time.time() - t0:.0f} s", flush=True)
    ys, preds = C.cross_fits(predictors, plan, tgts, folds, S.READOUTS, log=lambda m: print(m, flush=True))
    means = {(w, ro): C.view_mean(C.pair_a(ys, preds, new if w == "new" else rows, CB.K, ro))
             for w in WHERE for ro in S.READOUTS}
    out["a"] = {f"{w}_{ro}": {f"{p}->{t}": x for (p, t), x in m.items()} for (w, ro), m in means.items()}
    out["real"] = {f"{w}_{ro}": C.g_point(m, R_LABS, A_LABS)[0] for (w, ro), m in means.items()}
    out["own"] = {f"{w}_{ro}": CB.own_median(m, R_LABS) for (w, ro), m in means.items()}
    out["curves"] = {f"{w}_{ro}": CB.curves(m, R_LABS) for (w, ro), m in means.items()}
    out["bend_cost"] = {f"{w}_{ro}": [None] + [CB.bend_cost(m, R_LABS, g) for g in CB.GAMMAS[1:]]
                        for (w, ro), m in means.items()}
    out["around"] = {f"{w}_{ro}": around_medians(m) for (w, ro), m in means.items()}
    out["gate_r"] = {"median_a_all_R": out["own"]["all_kernel"], "reference": GATE_R,
                     "G_R_kernel": out["real"]["new_kernel"], "G_R_linear": out["real"]["new_linear"],
                     "stage287": REAL_287}
    gs, d = CB.delta(CB.GAMMAS, out["curves"]["new_kernel"], out["curves"]["new_linear"], out["real"]["new_kernel"],
                     out["real"]["new_linear"])
    out["gamma_star"], out["delta"] = gs, d
    lo, hi = CB.neighbours(CB.GAMMAS, gs)
    out["neighbours"] = [lo, hi]
    print(f"real G_R {out['real']['new_kernel']:+.4f} (linear {out['real']['new_linear']:+.4f}); gamma* {gs}, "
          f"Delta {d}; {time.time() - t0:.0f} s", flush=True)
    out["spectra"] = {f"{g:g}": CB.bend_spectrum(ys, preds, R_LABS, g, train, new) for g in (lo, hi)}
    Path(out_dir / "score.json").write_text(json.dumps(out, indent=1))
    bent2, plan2, err_f2, _, _ = predictors_of(codes, train, (lo, hi), key_extra=(1,), draw=1, around=False)
    out["gate_f"] = max(out["gate_f"], err_f2)
    ys2, preds2 = C.cross_fits(bent2, plan2, tgts, folds, S.READOUTS)
    second = {}
    for ro in S.READOUTS:
        merged = dict(means[("new", ro)])
        merged.update(C.view_mean(C.pair_a(ys2, preds2, new, CB.K, ro)))
        second[ro] = [CB.g_bent(merged, R_LABS, g, draw=1) for g in (lo, hi)]
    out["second_flows"] = {"gammas": [lo, hi], "kernel": second["kernel"], "linear": second["linear"],
                           "first_kernel": [out["curves"]["new_kernel"][CB.GAMMAS.index(g)] for g in (lo, hi)],
                           "first_linear": [out["curves"]["new_linear"][CB.GAMMAS.index(g)] for g in (lo, hi)]}
    out["seconds"] = round(time.time() - t0, 1)
    Path(out_dir / "score.json").write_text(json.dumps(out, indent=1))
    print(f"SCORE {out_dir / 'score.json'}", flush=True)


# --- the rules (PC) ------------------------------------------------------------------------------------------------


def fmt(x, d=3, sign=False):
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return "–"
    s = f"{x:+.{d}f}" if sign else f"{x:.{d}f}"
    return s.replace("+0.", "+.", 1).replace("-0.", "−.", 1) if sign else s.replace("-0.", "−.", 1).replace("0.", ".", 1)


def gates(sc, sim, score_path):
    g = {}
    gr = sc["gate_r"]
    g["R"] = (abs(gr["median_a_all_R"] - GATE_R) <= GATE_TOL
              and all(abs(gr[f"G_R_{ro}"] - REAL_287[ro]) <= GATE_TOL for ro in ("kernel", "linear")))
    steps = sc.get("steps", {})
    stops = sc.get("stage272_stops")
    g["T"] = (all(steps.get(f"Rstop_s{s}") == STOPS[s] for s in C.SEEDS)
              and sc["subjects"] == {"train": 1121, "heldout": 431}
              and (stops is None or all(int(stops[str(s)]) == STOPS[s] for s in C.SEEDS)))
    g["Z"] = sc["gate_z"] <= GATE_Z
    g["F"] = sc["gate_f"] <= GATE_F
    g["N"] = all(k in sim for k in ("m_B", "NB", "P", "readable"))
    g["S"] = not ID_PATTERN.search(Path(score_path).read_text(errors="ignore"))
    return g


def rules(score_path, sim_path, out_dir=None):
    out_dir = Path(out_dir or Path(score_path).parent)
    sc = json.loads(Path(score_path).read_text())
    sim = json.loads(Path(sim_path).read_text())
    g = gates(sc, sim, score_path)
    lines = ["Stage 289: is R_stop's lead over ae512 the same content, bent? (rules: causal/stage289/NOTES.md)", ""]
    lines.append("Gates: " + ", ".join(f"{k} {'passes' if v else 'FAILS'}" for k, v in g.items()))
    gr = sc["gate_r"]
    lines.append(f"  R: R_stop's median top-20 a over all people {gr['median_a_all_R']:.6f} (stage 272: {GATE_R}); "
                 f"real leads {fmt(gr['G_R_kernel'], 4, True)} (curved) and {fmt(gr['G_R_linear'], 4, True)} (straight), "
                 f"stage 287's {fmt(REAL_287['kernel'], 4, True)} and {fmt(REAL_287['linear'], 4, True)}")
    lines.append(f"  Z: {sc['gate_z']:.1e}; F: {sc['gate_f']:.1e}")
    m_b = sim.get("m_B")
    res = {"gates": g, "m_B": m_b, "gamma_star": sc["gamma_star"], "delta": sc["delta"],
           "readable": bool(sim.get("readable"))}
    if not all(g.values()):
        res["reading"] = None
        lines += ["", "A gate fails: nothing is read."]
        return finish(lines, res, out_dir)
    lines.append(f"Null check N: m_B {fmt(m_b, 4)}; N_B 'not a bend' (false) in {sim['NB']['not_bend']} of "
                 f"{sim['draws']['NB']} draws ({'passes' if sim['NB']['passes'] else 'FAILS'}); P 'not a bend' in "
                 f"{sim['P']['not_bend']} of {sim['draws']['P']} ({'passes' if sim['P']['passes'] else 'FAILS'})")
    gs, d = sc["gamma_star"], sc["delta"]
    lines += ["", "Rule B"]
    lines.append(f"  gamma* {fmt(gs, 3)}: the bend at which the bent copy's curved lead reaches the real "
                 f"{fmt(sc['real']['new_kernel'], 4, True)}")
    lines.append(f"  Delta {fmt(d, 4, True)}: the bent copy's straight lead there minus the real "
                 f"{fmt(sc['real']['new_linear'], 4, True)} (margin m_B {fmt(m_b, 4)})")
    if sim["readable"]:
        word = CB.reading(gs, d, m_b)
        res["reading"] = word
        lines.append(f"  Reading: **{word}**" + (" (no strength up to gamma 3 gives the lead)" if gs is None else ""))
    else:
        res["reading"] = None
        lines.append("  Not read: null check N's P or N_B failed, so the two readers cannot tell a bend from missing "
                     "content here; gamma* is described only.")
    described(sc, lines)
    res["figure"] = figure(sc, sim, out_dir)
    return finish(lines, res, out_dir)


def described(sc, lines):
    lines += ["", "Described: R_stop's lead over its bent copy at each strength (new people; all people in brackets)",
              "  gamma   curved   straight   straight - curved   the bend alone (a, seed j -> j)"]
    for i, g in enumerate(sc["gammas"]):
        ck, cl = sc["curves"]["new_kernel"][i], sc["curves"]["new_linear"][i]
        ak, al = sc["curves"]["all_kernel"][i], sc["curves"]["all_linear"][i]
        cost = sc["bend_cost"]["new_kernel"][i]
        lines.append(f"  {g:4.1f}   {fmt(ck, 4, True)} ({fmt(ak, 3, True)})   {fmt(cl, 4, True)} ({fmt(al, 3, True)})"
                     f"   {fmt(cl - ck, 4, True)}   {fmt(cost, 3) if cost is not None else '1 (the code)'}")
    rk, rl = sc["real"]["new_kernel"], sc["real"]["new_linear"]
    lines.append(f"  real (ae512): curved {fmt(rk, 4, True)}, straight {fmt(rl, 4, True)}, straight - curved "
                 f"{fmt(rl - rk, 4, True)}; R_stop's own median a {fmt(sc['own']['new_kernel'], 3)}")
    ar = sc["around"]["new_kernel"]
    lines.append(f"  What reads around the bend (a on new people, K'): a seed's code outside its top 20 → another "
                 f"seed's top 20 {fmt(ar['rest'], 3)}; its top 20 alone {fmt(ar['top'], 3)}")
    sh = list(sc["share_top20"].values())
    lines.append(f"  The top 20's share of each code's variance: {fmt(min(sh), 2)}–{fmt(max(sh), 2)}")
    for g, s in sc["spectra"].items():
        lines.append(f"  The bend's directions at gamma {g}: {s['n']:g} over theta .05 (median of six cases); leads of "
                     f"directions 1 and 10 {fmt(s['lead1'], 2, True)}, {fmt(s['lead10'], 2, True)} "
                     f"(R_stop's real: 16; +.26 to +.33; about +.1)")
    sf = sc["second_flows"]
    for i, g in enumerate(sf["gammas"]):
        lines.append(f"  Second set of flows at gamma {g:g}: curved {fmt(sf['kernel'][i], 4, True)} (first set "
                     f"{fmt(sf['first_kernel'][i], 4, True)}), straight {fmt(sf['linear'][i], 4, True)} "
                     f"({fmt(sf['first_linear'][i], 4, True)})")


def finish(lines, res, out_dir):
    text = "\n".join(lines) + "\n"
    (out_dir / "rules.txt").write_text(text)
    (out_dir / "rules.json").write_text(json.dumps(res, indent=1))
    print(text)
    return res


BLUE, RED, INK, MUTED, FAINT = "#257de0", "#ec4647", "#1f1f1f", "#6b6b6b", "#d9d9d9"


def figure(sc, sim, out_dir):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    gam = np.array(sc["gammas"])
    ck, cl = np.array(sc["curves"]["new_kernel"]), np.array(sc["curves"]["new_linear"])
    rk, rl = sc["real"]["new_kernel"], sc["real"]["new_linear"]
    gs, d = sc["gamma_star"], sc["delta"]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 4.6), gridspec_kw={"width_ratios": [1.25, 1]})
    a1.plot(gam, cl, color=RED, lw=2, marker="o", ms=6, label="straight reader (ridge)")
    a1.plot(gam, ck, color=BLUE, lw=2, marker="o", ms=6, label="curved reader (K′)")
    a1.axhline(rk, color=MUTED, lw=1, ls="--")
    a1.text(gam[0] + 0.05, rk + 0.004, f"real lead over ae512:\n{fmt(rk, 3, True)} curved, {fmt(rl, 3, True)} straight",
            color=INK, fontsize=9, va="bottom")
    if gs is not None:
        a1.axvline(gs, color=MUTED, lw=1, ls=":")
        a1.plot([gs], [rl + d], marker="o", ms=9, color=RED, mec="white", mew=1.5, zorder=5)
        a1.text(gs - 0.08, rl + d + 0.004, f"straight {fmt(rl + d, 3, True)} at γ* {fmt(gs, 2)}", color=INK,
                fontsize=9, ha="right", va="bottom")
    a1.set_xlabel("bend strength γ (0 = R_stop's code itself)")
    a1.set_ylabel("R_stop's lead over its bent copy (431 new people)")
    a1.set_title("A bend costs both readers, but the curved one less", loc="left", fontsize=10.5)
    a1.legend(frameon=False, loc="upper left", bbox_to_anchor=(0, 0.93))
    deltas = {k: [x for x in sim[k]["deltas"] if x is not None] for k in ("NB", "P")}
    names = {"NB": "worlds where the lead\nis a bend (N_B)", "P": "worlds where the lead is\ncontent A lacks (P)"}
    rng = np.random.default_rng(0)
    for i, k in enumerate(("NB", "P")):
        y = np.full(len(deltas[k]), i) + rng.uniform(-0.12, 0.12, len(deltas[k]))
        a2.plot(deltas[k], y, "o", ms=6, color=FAINT if k == "NB" else MUTED, mec=MUTED, mew=0.6, ls="none")
    if d is not None:
        a2.plot([d], [2], marker="D", ms=10, color=RED, mec="white", mew=1.5)
    m_b = sim["m_B"]
    for x in (-m_b, m_b):
        a2.axvline(x, color=INK, lw=1, ls="--")
    a2.axvline(0, color=MUTED, lw=0.8)
    a2.set_yticks([0, 1, 2], [names["NB"], names["P"], "ADNI: R_stop\nagainst ae512"])
    a2.set_ylim(-0.6, 2.6)
    a2.set_xlabel("Δ: straight lead at γ* minus the real straight lead")
    a2.set_title(f"Δ beyond ±m_B ({fmt(m_b, 3)}) means \"not a bend of this kind\"", loc="left", fontsize=10.5)
    for ax in (a1, a2):
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    fig.tight_layout()
    path = Path(out_dir) / "bend.png"
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)
    with open(Path(out_dir) / "bend.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["series", "gamma", "value"])
        w.writerows([["curved", g, x] for g, x in zip(gam, ck)] + [["straight", g, x] for g, x in zip(gam, cl)])
        w.writerows([["real_curved", "", rk], ["real_straight", "", rl], ["gamma_star", "", gs], ["delta", "", d],
                     ["m_B", "", m_b]])
        w.writerows([[f"delta_{k}", i, x] for k in ("NB", "P") for i, x in enumerate(deltas[k])])
    return str(path)


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("score")
    s.add_argument("out_dir")
    s.add_argument("--adni", required=True)
    s.add_argument("--bank2", required=True)
    r = sub.add_parser("rules")
    r.add_argument("--score", required=True)
    r.add_argument("--sim", required=True)
    r.add_argument("--out")
    a = p.parse_args()
    if a.cmd == "score":
        score(a.out_dir, a)
    else:
        rules(a.score, a.sim, a.out)


if __name__ == "__main__":
    main()
