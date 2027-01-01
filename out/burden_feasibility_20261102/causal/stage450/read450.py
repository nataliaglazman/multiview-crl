"""Stage 450, the job without a graphics card (rules: causal/stage450/RULES.md, frozen before any code of this stage): does a throwaway matching network help the 512 numbers before it? Nothing is trained here;
group results only leave the cluster.

  python read450.py join O ADNI            G2's curves, the people and form of every code (G3)
  python read450.py prepare O ADNI         stage 384's people, every code's products between people, the own parts
  python read450.py arms O --jobs J        readings of the 253 (stage 384's reader)
  python read450.py bias O --jobs J        bias left (stage 384's)
  python read450.py own O ADNI --function levels_real418.py --jobs J      own parts (stage 418's reading, through stage 424's add-on)
  python read450.py memorise O ADNI --jobs J     question 2 (stage 440's measure)
  python read450.py agree O ADNI --jobs J        question 3a
  python read450.py style O --jobs J             question 3b (stage 420's reading of style450.py's codes)
  python read450.py result O               gate G5, result.json, rule.txt
"""
import argparse
import json
import shutil
from pathlib import Path

import numpy as np

import fair344
import read384 as Q

H = Path(__file__).resolve().parent
SEEDS = (42, 1, 2)
FILES = {"T": ("stage404/exports/final_s{}_20000.npz", 20000), "AE": ("stage353/exports/final_s{}_40000.npz", 40000), "H": ("stage450/exports/H_s{}.npz", 20000),
         "S": ("stage333/exports/adni_n4_96_codebatch_predict0_c512_20k_j1p5_aeenc_scanonly_s{}_step20000.npz", 20000)}
KINDS = ("H", "T", "AE", "S")
Q.CODES = {"Rc0": Q.CODES["Rc0"]} | {f"{k}{i}": f.format(s) for k, (f, _) in FILES.items() for i, s in enumerate(SEEDS)}
Q.ARMS = {k: [[f"{k}{i}"] for i in range(3)] for k in KINDS}
READ, DROP, HALF, STYLE = .02, .08, .5, .05
SAVED = json.loads((H / "known450.json").read_text())
KEEP = {"reading": 5e-4, "drop": 2e-3, "faintest": 2e-3}
HOWS = ("side", "T1", "FLAIR")
OWN = ("own, faintest third", "own, all 253")


def join(o, adni):
    import score305 as S

    ids, info = S.export_of(adni / Q.CODES["Rc0"])[1], {}
    for s in SEEDS:
        c = json.loads((o / f"curves/H_s{s}.json").read_text())
        if c["seed"] != s or [r["step"] for r in c["curve"]] != list(range(0, 20001, 2000)):
            raise SystemExit(f"G2 FAILS: the run of seed {s} is not whole")
        info[str(s)] = {k: c[k] for k in ("start, H and T", "training", "how straight the head is (R2)")} | {"at step 20,000, H": c["curve"][-1], "at step 20,000, T": c["T's curve"][-1]}
    for k, path in Q.CODES.items():
        code, who, meta = S.export_of(adni / path)
        if not all(np.array_equal(np.asarray(who[p]).astype(str), np.asarray(ids[p]).astype(str)) for p in ids) or (k != "Rc0" and (code["train"].shape[2] != 512 or int(meta["step"]) != FILES[k[:-1]][1])):
            raise SystemExit(f"G3 FAILS: {k} has other people than stage 384's, another step, or not 512 numbers")
    if "_s450_head128_" not in str(S.export_of(adni / Q.CODES["H0"])[2]):
        raise SystemExit("G2 FAILS: H's code does not name its run")
    (o / "join.json").write_text(json.dumps(info, indent=1))
    print("JOINED", flush=True)


def prepare(o, adni):
    (o / "local").mkdir(exist_ok=True)
    shutil.copyfile(adni / "stage384/local/people.npz", o / "local/people.npz")
    if not (o / "local/own.npz").exists():
        (o / "local/own.npz").symlink_to((adni / "stage418d/local/own.npz").resolve())
    with np.load(o / "local/people.npz") as d, np.load(o / "local/own.npz") as e:
        if d["y"].shape != e["own"].shape:
            raise SystemExit("G3 FAILS: the own parts and the measures are not of the same people")
    for b in Q.CODES:
        if b != "Rc0":
            Q.gram(o, adni, b)
    print("PREPARED", flush=True)


# workers load this file by name, so that they have this stage's arms


def one(what, *t):
    import read450 as me

    getattr(me, what)(*t)


def spread(jobs, todo):
    from joblib import Parallel, delayed

    Parallel(n_jobs=jobs)(delayed(one)(*t) for t in todo)


def one_arm(o, *t):
    Q.arm_part(o, "all", *t)


def one_bias(o, *t):
    Q.bias_part(o, *t)


def one_own(o, function, name, how):
    import faint424 as F

    F.one(o, function, name, how)


def arms(o, jobs):
    (o / "parts").mkdir(exist_ok=True)
    spread(jobs, [("one_arm", o, k, r, h) for k in KINDS for r in range(3) for h in HOWS])
    print("ARMS", flush=True)


def bias(o, jobs):
    (o / "bias").mkdir(exist_ok=True)
    spread(jobs, [("one_bias", o, k, r, "side") for k in KINDS for r in range(3)])
    print("BIAS", flush=True)


def own(o, function, jobs):
    (o / "reads").mkdir(exist_ok=True)
    spread(jobs, [("one_own", o, function, f"{k}{r}", "side") for k in KINDS for r in range(3)])
    print("OWN", flush=True)


# --- question 2 --------------------------------------------------------------------------------------------------------


def memorise(o, adni, jobs):
    """Stage 440's memorise, for H, T and AE; that program's own functions, the same order of people."""
    import adni_anchors as A
    import mem440 as M
    from joblib import Parallel, delayed

    F, B = M.module("mem222", M.STAGES / "stage222/memorisation.py"), M.module("stab222", M.STAGES / "stage222/seed_stability.py")
    top, n = {}, None
    for k in ("H", "T", "AE"):
        for s in SEEDS:
            with np.load(adni / FILES[k][0].format(s)) as d:
                n = len(d["ids_train"])
                x = np.concatenate([d["code_train"], A.heldout_codes(d)], axis=1).astype(np.float64)
            top[k, s] = B.reduce(x, np.arange(n), M.TOP)
    labels = F.fold_labels(n)
    rows = Parallel(n_jobs=min(jobs, 3))(delayed(M.measured)({s: (top[k, s][:, :n], top[k, s][:, n:]) for s in SEEDS}, labels) for k in ("H", "T", "AE"))
    out = {k: {"own-part drop": [float({str(q): v for q, v in r.items()}[str(s)]["own"]["drop"]) for s in SEEDS], "plain, trained on and new": [list(M.plain_drop(top[k, s], n)) for s in SEEDS]} for k, r in zip(("H", "T", "AE"), rows)}
    (o / "memorise.json").write_text(json.dumps(out, default=float))
    print("MEMORISE", flush=True)


# --- question 3 --------------------------------------------------------------------------------------------------------


def one_agree(o, path, name):
    """R2 of each of one scan's 512 numbers from the other scan's 512, out of five folds of the people no network trained on: means over numbers and directions, (1 + 1,000 resamples of these people)."""
    import bias304 as F
    import read420 as R

    out = o / f"agree/{name}.npy"
    if out.exists():
        return
    x = Q.code_file(path)[0][:, int(np.load(o / "local/people.npz")["n_train"]) :].astype(np.float64)
    n = x.shape[1]
    w, order, got = F.weights(n, 450), np.random.default_rng(450).permutation(n), []
    for v in range(2):
        far, y = x[1 - v], (x[v] - x[v].mean(0)) / (x[v].std(0) + 1e-12)
        pred = np.zeros_like(y)
        for held in np.array_split(order, 5):
            fit = np.setdiff1d(np.arange(n), held)
            z = (far - far[fit].mean(0)) / (far[fit].std(0) + 1e-12)
            pred[held] = R.ridge(z @ z.T, y, fit, held)
        got.append((1 - F.unread(w, y, pred)).mean(1))
    np.save(out, np.mean(got, 0))
    print(f"AGREE {name}", flush=True)


def agree(o, adni, jobs):
    (o / "agree").mkdir(exist_ok=True)
    spread(jobs, [("one_agree", o, adni / Q.CODES[f"{k}{i}"], f"{k}{i}") for k in ("H", "T", "AE") for i in range(3)])
    print("AGREE", flush=True)


def one_style(o, name):
    import read420 as R

    R.style(o, name)


def style(o, jobs):
    spread(jobs, [("one_style", o, f"{k}{i}") for k in ("H", "T", "AE") for i in range(3)])
    print("STYLE", flush=True)


# --- the answers --------------------------------------------------------------------------------------------------------


def word_read(v):
    return "THE HEAD HELPS" if v[0] >= READ and v[1] > 0 else "NO GAIN WORTH HAVING" if v[2] < READ else "CAN'T TELL"


def word_drop(h, t):
    return "MUCH LESS" if h <= HALF * t else "LESS" if t - h >= DROP else "NOT CLEARLY LESS"


def word_style(less, more):
    met = [v[0] >= STYLE and v[1] > 0 for v in (less, more)]
    return "STYLE CREEPS IN" if any(met) else "NO SIGN OF MORE STYLE" if less[2] < STYLE and more[2] < STYLE else "CAN'T TELL"


def paper(read, style_word, bias_worse):
    if read != "THE HEAD HELPS":
        return "NOTHING CHANGES: the idea is dropped"
    if style_word != "NO SIGN OF MORE STYLE":
        return "NOT USED AS OUR CODE: at most a sentence in the appendix"
    return "NOTHING CHANGES: it reads better but leaves more bias" if bias_worse else "WORTH A CONFIRMATION on the two new splits"


def result(o):
    import all371 as X

    g = Q.groups()
    main = next(iter(g))
    mid, ends = fair344.drawn, lambda v: Q.ends(v, 95.0)
    line = lambda k, s, w: mid(Q.reading(o, k, s) @ w)
    out = {"R2": {}, "copies": {}, "gaps": {}, "bias": {}, "own": {}, "changed scans": {}}
    pairs = (("H", "T"), ("H", "AE"), ("T", "AE"), ("T", "S"))
    for s in (Q.BOTH, "one scan"):
        for k in KINDS:
            out["R2"][f"{k}; {s}"], out["copies"][f"{k}; {s}"] = ends(line(k, s, g[main])), (Q.reading(o, k, s)[:, 0] @ g[main]).tolist()
        for a, b in pairs:
            for n, w in g.items():
                out["gaps"][f"{a} - {b}; {s}; {n}"] = ends(line(a, s, w) - line(b, s, w))
    faint = np.isin(X.NAMES, json.loads((Path(__import__("faint424").__file__).parent / "groups419.json").read_text())["groups"]["faint"]) / 64
    for c, w in zip(OWN, (faint, g[main])):
        x = {k: mid(np.stack([1 - np.load(o / f"reads/{k}{i}_side.npy")[:, 253:506] for i in range(3)]) @ w) for k in KINDS}
        out["own"] |= {f"{k}; {c}": ends(v) for k, v in x.items()} | {f"{a} - {b}; {c}": ends(x[a] - x[b]) for a, b in pairs}
    mem = json.loads((o / "memorise.json").read_text())
    # gate G5: no answer is given if a saved number does not come out again
    far = {"T - S, reading": abs(out["gaps"][f"T - S; {Q.BOTH}; {main}"][0] - SAVED["T - S"]), "T - AE, reading": abs(out["gaps"][f"T - AE; {Q.BOTH}; {main}"][0] - SAVED["T - AE"])}
    drops = max(abs(a - b) for a, b in zip(mem["T"]["own-part drop"], SAVED["drops of T"]))
    third = abs(out["own"][f"T; {OWN[0]}"][0] - SAVED["T, faintest third"])
    if not (max(far.values()) <= KEEP["reading"] and drops <= KEEP["drop"] and third <= KEEP["faintest"]):
        raise SystemExit(f"G5 FAILS, no answer is given: readings {far}, T's drops within {drops:.4f}, T's faintest third within {third:.4f}")
    worse = False
    for key, name in (("bias", "gentler"), ("usual", "usual")):
        x = {k: mid(np.stack([np.load(o / f"bias/{k}_{i}_side.npz")[key] for i in range(3)]) @ g[main]) for k in KINDS}
        out["bias"] |= {f"{k}; {name}": ends(v) for k, v in x.items()} | {f"{a} leaves less than {b}; {name}": ends(x[b] - x[a]) for a, b in pairs}
        worse |= ends(x["T"] - x["H"])[2] < 0
    x = {k: mid(np.stack([np.load(o / f"agree/{k}{i}.npy") for i in range(3)])) for k in ("H", "T", "AE")}
    out["agreement"] = {k: ends(v) for k, v in x.items()} | {"T - H": ends(x["T"] - x["H"]), "AE - H": ends(x["AE"] - x["H"])}
    d = {k: [np.load(o / f"parts/style_{k}{i}.npz") for i in range(3)] for k in x}
    for change in ("curve", "moved"):
        for what in ("read", "moved"):
            y = {k: mid(np.stack([z[f"{change}|{what}"].mean(0) for z in v])) for k, v in d.items()}
            out["changed scans"] |= {f"{change}; {what}; {k}": ends(v) for k, v in y.items()} | {f"{change}; {what}; H - {b}": ends(y["H"] - y[b]) for b in ("T", "AE")}
    med = {k: float(np.median(v["own-part drop"])) for k, v in mem.items()}
    q1, less, more = out["gaps"][f"H - T; {Q.BOTH}; {main}"], out["agreement"]["T - H"], out["changed scans"]["curve; read; H - T"]
    out["words"] = {"1. reads better": word_read(q1), "2. memorises less": word_drop(med["H"], med["T"]), "3. style": word_style(less, more)}
    out["paper"], out["memorise"], out["runs"] = paper(out["words"]["1. reads better"], out["words"]["3. style"], bool(worse)), mem, json.loads((o / "join.json").read_text())
    (o / "result.json").write_text(json.dumps(out, indent=1, default=float))
    f = lambda v: f"{v[0]:+.4f} [{v[1]:+.4f}, {v[2]:+.4f}]"
    text = [f"GATES PASS: readings within {max(far.values()):.1e}, T's drops within {drops:.1e}, T's faintest third within {third:.1e}", f"1. DOES IT READ BETTER? H - T, both scans, 253 measures: {f(q1)}: {out['words']['1. reads better']}",
            f"2. DOES IT MEMORISE LESS? own-part drop, median: H {med['H']:.3f}, T {med['T']:.3f}, AE {med['AE']:.3f}: {out['words']['2. memorises less']}",
            f"3. DOES STYLE CREEP IN? {out['words']['3. style']}", f"   a. agreement of the two scans' codes, T - H: {f(less)}", f"   b. brightness read from the code, H - T: {f(more)}", f"FOR THE PAPER: {out['paper']}", "", "GIVEN WITH INTERVALS"]
    for part in ("R2", "gaps", "bias", "own", "agreement", "changed scans"):
        text += [f"  {part}: {k}: {f(v)}" for k, v in out[part].items()]
    text += [f"  copies, {k}: {[round(z, 4) for z in v]}" for k, v in out["copies"].items()] + [f"  memorising, {k}: {json.dumps(v)}" for k, v in mem.items()] + [f"  run {k}: {json.dumps(v)}" for k, v in out["runs"].items()]
    (o / "rule.txt").write_text("\n".join(text) + "\n")
    print("\n".join(text[:8]) + "\nRESULT", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("cmd")
    p.add_argument("o", type=Path)
    p.add_argument("adni", type=Path, nargs="?")
    p.add_argument("--jobs", type=int, default=8)
    p.add_argument("--function", type=Path)
    a = p.parse_args()
    {"join": lambda: join(a.o, a.adni), "prepare": lambda: prepare(a.o, a.adni), "arms": lambda: arms(a.o, a.jobs), "bias": lambda: bias(a.o, a.jobs), "own": lambda: own(a.o, a.function, a.jobs),
     "memorise": lambda: memorise(a.o, a.adni, a.jobs), "agree": lambda: agree(a.o, a.adni, a.jobs), "style": lambda: style(a.o, a.jobs), "result": lambda: result(a.o)}[a.cmd]()


if __name__ == "__main__":
    main()
