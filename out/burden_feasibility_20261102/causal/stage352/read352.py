"""Stage 352, part 1: the settings check and the read (rules: NOTES.md). From the repo root.

    python .../stage352/read352.py settings                      # every run is stage 302's Rr run of the same seed but for the loss, and starts as it did
    python .../stage352/read352.py read [--workers 6]            # the counts, the paired difference, the bias; writes run/read352.txt, run/scores352.json
    python .../stage352/read352.py mock FOLDER [--tasks 10]      # testing: Rr's own codes in the new arm's place; never a result

Reused unchanged: stage 278's kernel readout, stage 302's effect task and words, and its paired comparison of two joins (wr302.py).
"""
import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

S = Path(__file__).resolve().parent
sys.path[:0] = [str(S.parent / "stage302"), str(S)]
import wr302 as W  # noqa: E402  (it puts stages 278 and 296 on the path)

R, S6, D, ROOT, SEEDS = W.R, W.S6, W.D, W.ROOT, W.SEEDS
OLD = R.S  # stage 302's folder
STEM = "ssl_aeenc_scanonly_t104_causal_nofield_fixedpos_s302a_cube_nb1999_codebatch_predict0_c8_20k_reconly"
MAY = {"bank", "out", "recon_only", "recon_weight", "resume_every"}
KEEPS, NOT, UNCLEAR = "a region code keeps the spot with an autoencoder too", "it does not", "unclear"
UNDERTRAINED = "undertrained, no claim"
START = 2e-3


def numbers(x, path=""):
    if isinstance(x, dict):
        return {k: v for key, y in x.items() for k, v in numbers(y, f"{path}/{key}").items()}
    return {path: float(x)} if isinstance(x, (int, float)) else {}


def same_run(mine, partner):
    """What is wrong with a run against its partner (two loaded reports); empty if nothing."""
    a, b = mine["args"], partner["args"]
    wrong = [f"{k}: {a.get(k)} / {b.get(k)}" for k in sorted((set(a) | set(b)) - MAY) if a.get(k) != b.get(k)]
    if a.get("recon_only") != "True" or b.get("recon_only", "False") != "False" or a.get("recon_weight") != "1":
        wrong.append("the loss is not the one meant")
    if Path(a["bank"]).name != "bank_causal_nofield_fixedpos_s302a_cube_s352" or Path(b["bank"]).name != "bank_causal_nofield_fixedpos_s302a_cube":
        wrong.append(f"the banks are {a['bank']} and {b['bank']}")
    x, y = (numbers(r["history"][0]["test"]) for r in (mine, partner))
    apart = max((abs(x[k] - y[k]) for k in x), default=9.0) if x.keys() == y.keys() else 9.0
    if apart > START:
        wrong.append(f"they start apart by {apart:.4f}")
    if [r["step"] for r in mine["history"]] != [r["step"] for r in partner["history"]]:
        wrong.append("other evaluations")
    return wrong, apart


def settings(seeds=SEEDS):
    bad = {}
    for s in seeds:
        mine, partner = (json.loads((D / "runs" / n / "report.json").read_text()) for n in (f"{STEM}_s{s}", R.run_name("a", "rr", s)))
        wrong, apart = same_run(mine, partner)
        print(f"seed {s}: " + ("; ".join(wrong) if wrong else f"Rr's settings but for the loss; the same start (within {apart:.1e})"))
        if wrong:
            bad[s] = wrong
    print("SETTINGS " + ("FAIL" if bad else "PASS"), flush=True)
    return not bad


def word(held, trained):
    if held >= 5:
        return KEEPS
    if held >= 3:
        return UNCLEAR
    return NOT if trained else UNDERTRAINED


def paired(mine, theirs):
    from scipy.stats import t

    d = np.asarray(mine) - np.asarray(theirs)
    half = t.ppf(0.975, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d))
    return [float(d.mean()), float(d.mean() - half), float(d.mean() + half)]


def read(workers, mock=None, tasks=100):
    import effect302 as E
    import tally as T

    stage = Path(mock).resolve() if mock else S
    (stage / "run").mkdir(parents=True, exist_ok=True)
    whole = {s: OLD / "bundles" / f"{R.run_name('a', 'w', s)}.npz" for s in SEEDS}
    rr = {s: OLD / "bundles" / f"{R.run_name('a', 'rr', s)}.npz" for s in SEEDS}
    mine = rr if mock else {s: S / "bundles" / f"{STEM}_s{s}.npz" for s in SEEDS}
    if not mock:
        if not settings():
            raise SystemExit("the settings check fails")
        for s in SEEDS:
            meta = json.loads(str(np.load(mine[s], allow_pickle=True)["meta"]))
            if int(meta["step"]) != 20000 or not S6.finished(S6.log_text(f"{STEM}_s{s}")) or "stage302" not in meta:
                raise SystemExit(f"seed {s}: not a finished run read at step 20,000")
    import incube352 as I

    check = {"passes": True, "good": "mock", "runs": []} if mock else I.judge([json.loads((S / "incube" / f"s{s}.json").read_text()) for s in SEEDS], json.loads(I.YARD.read_text()))
    e10 = json.loads((D / "causal" / "stage277" / "a10.json").read_text())
    path = lambda p: str(Path(p).relative_to(ROOT))
    jobs = [(f"ae_s{s}", "ae", path(p)) for s, p in mine.items()] + [(f"rr_s{s}", "rr", path(p)) for s, p in rr.items()]
    jobs += [(f"fr_s{s}", "fr", path(str(p)[:-4] + ".floor.npz")) for s, p in rr.items()] + [(f"g_{k}", "g", v["path"]) for k, v in e10.items() if k.startswith("e10_")]
    with ProcessPoolExecutor(workers) as pool:
        rows = dict(pool.map(T.one, jobs))
    names = rows["ae_s6"]["names"]
    if names[3] != "spot" or len(names) != 8:
        raise SystemExit(f"the factors are {names}")
    i = names.index("spot")
    group = {k: [rows[f"{k}_s{s}"] for s in SEEDS] for k in ("ae", "rr", "fr")}
    spot = {k: [S6.lower(r, i) for r in v] for k, v in group.items()}
    saved = json.loads((OLD / "run" / "scores.json").read_text())["rows"]
    again = max(abs(S6.lower(rows[f"rr_s{s}"], i) - S6.lower(saved[f"rr_s{s}"], i)) for s in SEEDS)
    complete = sum(v["complete"] for k, v in rows.items() if k.startswith("g_"))
    gates = {"Rr's saved spot readings repeat (within 1e-6)": again <= 1e-6, "stage 277's ten codes read complete": complete == 10}
    held = S6.held_count(group["ae"], names, "spot")
    effect = E.run(whole, mine, stage / "run", workers, tasks)
    joins = W.joins_compared(W.fits(stage / "run" / "effect_fits.csv"), W.fits(OLD / "run" / "effect_fits.csv"), tasks)
    gates["the W-alone fits are stage 302's"] = max(v["alone_differs_by"] for v in joins.values()) <= 1e-9
    report = {"held": held, "word": word(held, check["passes"]) if all(gates.values()) else "not read: a gate fails", "check": check, "gates": gates, "spot": spot,
              "paired": paired(spot["ae"], spot["rr"]), "parts": {k: S6.describe(v, names) for k, v in group.items()}, "effect": effect, "bias word": R.r3_word(effect), "joins": joins}
    (stage / "run" / "scores352.json").write_text(json.dumps({"rows": rows, "report": report}, indent=1) + "\n")
    f = lambda x: f"{x[0]:+.3f} [{x[1]:+.3f}, {x[2]:+.3f}]"
    lines = ["Stage 352, part 1: an autoencoder on the region (17-voxel cube) that holds the faint spot" + ("   MOCK: contrastive codes in its place, not a result" if mock else "")]
    lines += [f"gate: {k}: {'passes' if v else 'FAILS'}" for k, v in gates.items()]
    lines += [f"training check inside the cube: {'passes' if check['passes'] else 'FAILS'} ({check['good']} of 10 runs)",
              *(f"   seed {r['seed']}: {r['share']:.2f} of the 8 components' gain; last quarter {r['fall']:+.1%}" for r in check["runs"]),
              f"SPOT HELD IN {held} OF 10 (contrastive, Rr: {S6.held_count(group['rr'], names, 'spot')}): {report['word'].upper()}",
              "   seed          " + " ".join(f"{s:5d}" for s in SEEDS), "   autoencoder   " + " ".join(f"{v:5.2f}" for v in spot["ae"]), "   contrastive   " + " ".join(f"{v:5.2f}" for v in spot["rr"]),
              "   untrained     " + " ".join(f"{v:5.2f}" for v in spot["fr"]), f"   paired difference, autoencoder minus contrastive: {f(report['paired'])}",
              "median reading of each factor's own part (codes at .40 or more)"]
    lines += [f"   {k}: " + " ".join(f"{n[:5]} {report['parts'][k][n]['median']:.2f} ({report['parts'][k][n]['held']})" for n in names) for k in ("ae", "rr", "fr")]
    lines.append(f"BIAS with the region autoencoder's code beside W: {report['bias word']}")
    for view, cell in effect["views"].items():
        b, d, g = cell["bias"]["on"], cell["joined"]["D"], joins[view]["gap"]
        lines.append(f"   {view}: W alone {b['alone']:+.4f}, joined {b['joined']:+.4f}, shuffled {b['shuffled']:+.4f}, true spot {b['given']:+.4f}; D {d[0]:+.4f} [{d[1]:+.4f}, {d[2]:+.4f}]; "
                     f"bias of this join minus bias of W + Rr {g[0]:+.4f} [{g[1]:+.4f}, {g[2]:+.4f}]")
    text = "\n".join(lines) + "\n"
    (stage / "run" / "read352.txt").write_text(text)
    print(text)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("step", choices=("settings", "read", "mock"))
    p.add_argument("folder", nargs="?")
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--tasks", type=int, default=10)
    a = p.parse_args()
    if a.step == "settings":
        sys.exit(not settings())
    read(a.workers) if a.step == "read" else read(a.workers, a.folder, a.tasks)


if __name__ == "__main__":
    main()
