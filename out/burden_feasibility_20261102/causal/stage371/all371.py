"""Stage 371 (rules in causal/stage371/NOTES.md, written before this code or any score): bias left and reading over all 253 FreeSurfer measures, each family counting alike, from saved
codes. Stage 344's bias test (ways323.estimate), unchanged. Nothing is trained. Group results only: no subject ID, no per-person value.

  python all371.py list                                                                    # the parts: TEST CODE HOW CHUNK
  python all371.py files --adni DIR                                                        # gate G1
  python all371.py twins FOLDS.npy COUNT.json INPUT_FLAGS     # near-twins; FOLDS holds row numbers and stays in the pod
  python all371.py score OUT.npz --test bias|twin|again|true --kind K --how H --chunk I [--folds F] INPUT_FLAGS
  python all371.py join OUT.json GATES.json --parts DIR --adni DIR --twins COUNT.json      # writes OUT.json only if every gate passes
  python all371.py rule OUT.json GATES.json [--out TXT]
"""
import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np

import both304 as B
import fair344 as O
import one339 as N
import pairs328 as P
import ways323 as M

H = Path(__file__).resolve().parent
LIST = json.loads((H / "measures371.json").read_text())["measures"]
NAMES = [x["name"] for x in LIST]
FAMILIES = ("volumes inside the brain", "cortical area", "cortical volume", "cortical thickness")
SIZES, PEOPLE, NEW_PEOPLE, CHUNKS, OLD_CHUNKS = (48, 69, 68, 68), 982, 272, 18, 6
HOWS, SCANS = ("T1", "FLAIR", "side"), {"one scan": "one", "both scans": "side"}

TWO = "adni_n4_96_codebatch_predict0_c512_20k_j1p5_{}_scanonly_s{}_step20000.npz"
ONE = "adni_n4_192_codebatch_predict0_c512_20k_j3_{}5_scanonly_s{}_step{}.npz"
SIX = "adni_n4_96_codebatch_predict0_c512_20k_j3_aeenc_scanonly_s{}_step{}k.npz"
FILES = {  # {code: [(file, checksum) of seeds 42, 1, 2]}
    "Se": [("stage333/exports/" + TWO.format("aeenc", s), h) for s, h in ((42, "8f8d0ba8fc6c"), (1, "f0a165c58f89"), (2, "e36dc258eb2e"))],
    "T40": [(f"stage353/exports/final_s{s}_40000.npz", h) for s, h in ((42, "83002e4d6751"), (1, "216469a0f975"), (2, "7ffb52cc6255"))],
    "F16": [(f"stage330/joined/F16_s{s}.npz", h) for s, h in ((42, "8e14e1679c13"), (1, "728fb4f9e34c"), (2, "7fa6fdb5dec1"))],
    "R1": [("stage290/exports/" + ONE.format("aeenc", s, k), h) for s, k, h in ((42, "16k", "8692c5af8675"), (1, "10k", "2a2a2f66e123"), (2, "12k", "3a5f6d91ff55"))],
    "Qe": [("stage344/exports/" + TWO.format("aerecon", s), h) for s, h in ((42, "803cb3936fd1"), (1, "3fd67c278a25"), (2, "09a1c980dd15"))],
    "R1e": [("stage276/exports/" + ONE.format("aeenc", s, "20k"), h) for s, h in ((42, "e8bf61fdcb94"), (1, "6f381b40e77e"), (2, "b732de19d0fd"))],
    "P1e": [("stage344/exports/" + ONE.format("aerecon", s, 20000), h) for s, h in ((42, "5cc6881228cb"), (1, "87b7ac442339"), (2, "a7bf4a680348"))],
    "ER": [(f"stage305/joined/R512_s{s}.npz", h) for s, h in ((42, "f029bdc77ad7"), (1, "09cadd78472d"), (2, "07a93aa4d33b"))],
    "Rstop": [("stage272/exports_ckpt/" + SIX.format(s, k), h) for s, k, h in ((42, 8, "29212ee9aaf6"), (1, 16, "0dd3c0132ad9"), (2, 8, "2de3e93819fb"))],
    "W16": [("stage350/joined/W16_s0.npz", "a29946f53382")],
    "Ap": [("stage352/joined/Ap_s42.npz", "ce88f95a1a57")],
    "PC64": [("stage317/codes/image_s0.npz", "b136692b7a7d")],
}
SEEDS, LONE = ("42", "1", "2"), ("W16", "Ap", "PC64")
UNITS = {k: 64 if k == "PC64" else 512 for k in FILES}
SAVED = {"Se": "stage344/parts/bias_Se_{h}_{i}of6.npz", "T40": "stage353/parts/bias_T40_{h}_{i}of6.npz", "F16": "stage339/parts/bias_F16_{h}_{i}of6.npz", "R1": "stage328/parts/bias_R1_{h}_{i}of6.npz",
         "Qe": "stage344/parts/bias_Qe_{h}_{i}of6.npz", "R1e": "stage344/parts/bias_R1e_{h}_{i}of6.npz", "P1e": "stage344/parts/bias_P1e_{h}_{i}of6.npz", "ER": "stage350/parts/bias_E_{h}_{i}of6.npz",
         "Rstop": "stage350/parts/bias_R_{h}_{i}of6.npz", "W16": "stage350/parts/bias_W16_{h}_{i}of6.npz", "Ap": "stage352/parts/bias_Ap_{h}_{i}of6.npz", "PC64": "stage323b/parts/best_both_image_{i}of6.npz"}
WORDS = {"Se": "contrastive, 2 mm", "T40": "tuned autoencoder, 2 mm", "F16": "16 regions, 1 mm", "R1": "whole brain, 1 mm, own best step", "Qe": "stage 344's autoencoder, 2 mm", "R1e": "contrastive, 1 mm, step 20,000",
         "P1e": "autoencoder, 1 mm, step 20,000", "ER": "16 regions, 2 mm", "Rstop": "whole brain, 2 mm (R_stop)", "W16": "16 whole-brain networks, 2 mm", "Ap": "region autoencoder, 1 mm", "PC64": "64 principal components"}
# (first, second, seed 42 alone?)
ASK = {"QUESTION 1": ("Se", "T40", False), "QUESTION 2": ("F16", "R1", False), "beside: Se - Qe": ("Se", "Qe", False), "beside: R1e - P1e": ("R1e", "P1e", False), "beside: ER - R_stop": ("ER", "Rstop", False),
       "beside: ER - W16": ("ER", "W16", False), "beside: F16 seed 42 - Ap seed 42": ("F16", "Ap", True), "beside: Se - 64 components": ("Se", "PC64", False)}
MAIN = (("QUESTION 1", "one scan"), ("QUESTION 2", "one scan"), ("QUESTION 2", "both scans"))
SHUFFLED, TWINNED, AGAIN = "X", ("Se", "T40"), (("Se", "T1"), ("T40", "T1"), ("F16", "side"), ("R1", "side"))
PARTS = ([("again", k, h, "0") for k, h in AGAIN] + [("true", "true", "none", str(i)) for i in range(CHUNKS)] + [("bias", SHUFFLED, h, str(i)) for h in ("T1", "side") for i in range(CHUNKS)]
         + [("bias", k, h, str(i)) for k in FILES for h in HOWS for i in range(CHUNKS)] + [("twin", k, h, str(i)) for k in TWINNED for h in ("T1", "FLAIR") for i in range(CHUNKS)])
LINE, SIGN = {"bias": 0.02, "reading": 0.01}, {"bias": -1, "reading": 1}
SAME, ROUND, CONTROL, TRUE, RULE, MOVE, NEAR = 1e-6, 1e-5, 0.02, 0.02, 0.04, 0.005, 0.80
KEYS = ("price", "unread", "bias", "spread")
GROUPS = {"253, families alike": None, "253, plain mean": lambda x: True, "the 84": lambda x: x["old"], "the other 169": lambda x: not x["old"], **{f: (lambda x, f=f: x["family"] == f) for f in FAMILIES}}
COUNTS = "253, families alike"


def name_of(test, kind, how, chunk):
    return f"{test}_{kind}_{how}_{chunk}"


def chunk_of(test, i):
    """The measures of one part, in the order they are scored. Chunks 0 to 5 are stage 344's; "again" takes the first of each of chunks 0 to 13."""
    chunks = [[x["name"] for x in LIST if x["chunk"] == j] for j in range(CHUNKS)]
    return [c[0] for c in chunks[:14]] if test == "again" else chunks[int(i)]


# --- the codes -------------------------------------------------------------------------------------------------------


def files_cmd(a):
    """G1."""
    ids = None
    for kind, runs in FILES.items():
        assert len(runs) == (1 if kind in LONE else 3)
        for f, sha in runs:
            got = hashlib.sha256((Path(a.adni) / f).read_bytes()).hexdigest()[:12]
            if got != sha:
                raise SystemExit(f"GATE G1 FAILS: {f} is {got}, not {sha}")
            with np.load(Path(a.adni) / f) as d:
                here = [d[x].astype(str).tolist() for x in ("ids_train", "ids_val", "ids_test")]
                ids = ids or here
                if here != ids or d["code_train"].shape[2] != UNITS[kind]:
                    raise SystemExit(f"GATE G1 FAILS: {f} holds other people, another order or another width")
    print("G1 passes:", sum(len(v) for v in FILES.values()), "code files are the named ones, the same people in the same order", flush=True)


def load(adni, kind):
    import adni_anchors as A

    kind = "Se" if kind == SHUFFLED else kind
    reps, ids = A.representations({f"{kind}_{i}": str(Path(adni) / f) for i, (f, _) in enumerate(FILES[kind])}, {}, [], None)
    assert all(r[1] == UNITS[kind] for r in reps.values()), "another width"
    return reps, ids


def table(ids, a):
    names, rows, y, _, seed = B.table("whole", ids, a)
    held = rows >= len(ids[0])
    assert set(names) == set(NAMES) and len(names) == len(NAMES), "another table of measures"
    assert (len(rows), int(held.sum())) == (PEOPLE, NEW_PEOPLE), "another set of people"
    return list(names), rows, y, held, seed


# --- near-twins --------------------------------------------------------------------------------------------------------


def alike(x):
    """Pairs of people whose scans x (people, ...) correlate at NEAR or more (tune353.closest: voxels that are not empty in at least half of the people), and the largest correlation."""
    mask = sum((x[s : s + 64] != 0).sum(0) for s in range(0, len(x), 64)) >= 0.5 * len(x)
    z = np.empty((len(x), int(mask.sum())), np.float32)
    for i in range(len(x)):
        v = np.asarray(x[i], np.float32)[mask]
        v -= v.mean()
        z[i] = v / max(float(np.linalg.norm(v)), 1e-12)
    r = z @ z.T
    np.fill_diagonal(r, -np.inf)
    return np.argwhere(np.triu(r >= NEAR, 1)), float(r.max())


def together(folds, pairs):
    """The folds with each pair in one: the second person moves to the first one's fold. Repeated until nothing moves, so chains of pairs end up together."""
    at = np.empty(sum(len(f) for f in folds), int)
    for j, f in enumerate(folds):
        at[f] = j
    before = at.copy()
    for _ in range(len(at)):
        old = at.copy()
        for i, j in pairs:
            at[[i, j]] = at[i]
        if np.array_equal(at, old):
            break
    assert all(at[i] == at[j] for i, j in pairs)
    return at, int((at != before).sum())


def twins_cmd(a):
    import code_to_code as T

    _, ids = load(a.adni, "Se")
    _, rows, _, _, _ = table(ids, a)
    scans, order = [], np.concatenate(ids).astype(str)
    names = np.concatenate([np.load(Path(a.bank2) / f"{s}_ids.npy", allow_pickle=True).astype(str) for s in ("train", "val", "test")])
    assert np.array_equal(names, order), "the scans hold other people, or another order"
    start = 0
    for s in ("train", "val", "test"):
        x = np.load(Path(a.bank2) / f"{s}_t1.npy", mmap_mode="r")
        scans.append(np.asarray(x[rows[(rows >= start) & (rows < start + len(x))] - start]))
        start += len(x)
    pairs, largest = alike(np.concatenate(scans))
    folds = T.fold_list(len(rows))
    at, moved = together(folds, pairs)
    np.save(a.out, at)
    Path(a.count).write_text(json.dumps({"pairs": len(pairs), "largest": largest, "moved": moved, "people": len(rows), "folds": np.bincount(at, minlength=len(folds)).tolist()}))
    print(f"TWINS {len(pairs)} pairs among {len(rows)} people (5 expected), largest correlation {largest:.3f}; {moved} people move to another fold", flush=True)


# --- the parts -------------------------------------------------------------------------------------------------------


def score_cmd(a):
    """fair344.bias_cmd with these codes and measures."""
    import code_to_code as T

    t0 = time.time()
    if a.test == "twin":
        at = np.load(a.folds)
        T.fold_list = lambda n: [np.where(at == j)[0] for j in range(at.max() + 1)] if n == len(at) else None
    reps, ids = load(a.adni, "Se" if a.test == "true" else a.kind)
    names, rows, y, held, seed = table(ids, a)
    want = chunk_of(a.test, a.chunk)
    y = y[:, [names.index(x) for x in want]]
    if a.test == "true":  # each measure adjusted for by itself
        each = [M.estimate(y[:, [j]], y[:, [j]], [x], held, seed) for j, x in enumerate(want)]
        got, labels = [tuple(np.concatenate([e[i] for e in each], axis=-1) for i in range(4))], ["true"]
    else:
        order = np.random.default_rng(371).permutation(len(rows)) if a.kind == SHUFFLED else np.arange(len(rows))
        got, labels = [M.estimate(P.columns(r, a.how)[rows][order], y, want, held, seed) for r in reps.values()], list(reps)
    np.savez(a.out, names=want, labels=labels, ways=M.WAYS, held=int(held.sum()), price=got[0][0], **{k: np.array([g[j] for g in got]) for j, k in ((1, "unread"), (2, "bias"), (3, "spread"))})
    print(f"PART {a.test} {a.kind} {a.how} {a.chunk}: {len(want)} measures, {len(got)} runs, {int(held.sum())} new people, {time.time() - t0:.0f} s", flush=True)


# --- the join --------------------------------------------------------------------------------------------------------


def whole(parts, test, kind, how):
    """price (1001, 253), reading, bias (gentler) and usual bias (runs, 1001, 253), measures in this stage's order."""
    got = {}
    for i in range(CHUNKS):
        with np.load(Path(parts) / f"{name_of(test, kind, how, i)}.npz") as d:
            ways = d["ways"].astype(str).tolist()
            assert d["names"].astype(str).tolist() == chunk_of(test, i) and int(d["held"]) == NEW_PEOPLE and np.isfinite(d["bias"]).all() and np.isfinite(d["unread"]).all()
            assert len(d["labels"]) == (1 if kind in LONE or test == "true" else 3)
            g, u = d["bias"][:, ways.index(M.GENTLE)], d["bias"][:, ways.index("as now")]
            for j, x in enumerate(d["names"].astype(str)):
                got[x] = d["price"][:, j], 1 - d["unread"][:, :, j], g[:, :, j], u[:, :, j]
    return dict(zip(("price", "reading", "bias", "usual"), (np.stack([got[x][k] for x in NAMES], -1) for k in range(4))))


def weights(group):
    if group == COUNTS:
        return np.array([1 / (len(FAMILIES) * SIZES[FAMILIES.index(x["family"])]) for x in LIST])
    w = np.array([float(GROUPS[group](x)) for x in LIST])
    return w / w.sum()


def spread_of(x, alone):
    """(runs, 1 + resamples) -> (1 + draws,): the middle run. People and runs drawn again (fair344.drawn); alone: people only."""
    return np.median(x, axis=0) if alone else O.drawn(x)


def join(a):
    parts, adni = Path(a.parts), Path(a.adni)
    value = {(k, h): whole(parts, "bias", k, h) for k in FILES for h in HOWS} | {(SHUFFLED, h): whole(parts, "bias", SHUFFLED, h) for h in ("T1", "side")}
    true = whole(parts, "true", "true", "none")
    twin = {(k, h): whole(parts, "twin", k, h) for k in TWINNED for h in ("T1", "FLAIR")}
    price, family = value["Se", "T1"]["price"], weights(COUNTS)
    # the gates, before any gap
    g = {"G1": {"files": sum(len(v) for v in FILES.values())}}  # the job ran files_cmd; it stops there if a file differs
    g["G2"] = {f"{k} {h}": max(N.distance(parts / f"{name_of('bias', k, h, i)}.npz", adni / SAVED[k].format(h=h, i=i), KEYS) for i in range(OLD_CHUNKS)) for k in FILES for h in HOWS if k != "PC64" or h == "side"}
    g["G2"]["nothing adjusted"] = max(N.far(v["price"], price) for v in [*value.values(), true, *twin.values()])
    g["G3"] = {}
    for k, h in AGAIN:
        with np.load(parts / f"{name_of('again', k, h, 0)}.npz") as d:
            far = 0.0
            for j, x in enumerate(d["names"].astype(str)):
                with np.load(parts / f"{name_of('bias', k, h, LIST[NAMES.index(x)]['chunk'])}.npz") as e:
                    i = e["names"].astype(str).tolist().index(x)
                    far = max(far, *(N.far(d[key][..., j], e[key][..., i]) for key in KEYS))
            assert len(d["names"]) == 14
            g["G3"][f"{k} {h}"] = far
    nothing = float(price[0] @ family)
    g["G4"] = {"nothing adjusted": nothing, **{h: float(np.median(value[SHUFFLED, h]["bias"][:, 0] @ family)) for h in ("T1", "side")}}
    g["G5"] = {f: float(np.abs(true["bias"][0, 0]) @ weights(f)) for f in FAMILIES}
    Path(a.gates).write_text(json.dumps(g))
    if not all(passed(g).values()):
        print("JOINED: a gate fails, so no comparison was computed", flush=True)
        return
    for store in (value, twin):
        for k in {k for k, _ in store if (k, "FLAIR") in store}:
            store[k, "one"] = {x: (store[k, "T1"][x] + store[k, "FLAIR"][x]) / 2 for x in store[k, "T1"]}
    out = {"twins": json.loads(Path(a.twins).read_text()), "nothing adjusted": {w: float(price[0] @ weights(w)) for w in GROUPS}, "answers": {}, "twin answers": {}, "codes": {}, "rule": {}}

    def gap(store, first, second, seed42, h, y, w):
        x, z = (store[k, h][y] @ w for k in (first, second))
        x = x[:1] if seed42 else x
        alone = min(len(x), len(z)) == 1
        return O.ends(SIGN.get(y, -1) * (spread_of(x, alone) - spread_of(z, alone)))

    for scans, h in SCANS.items():
        for y in ("bias", "reading", "usual"):
            for group in GROUPS:
                w = weights(group)
                for ask, (p, q, s) in ASK.items():
                    out["answers"][f"{ask}; {scans}; {y}; {group}"] = gap(value, p, q, s, h, y, w)
                if h == "one":
                    out["twin answers"][f"QUESTION 1; {scans}; {y}; {group}"] = gap(twin, *ASK["QUESTION 1"], h, y, w)
                for k in FILES:
                    x = value[k, h][y] @ w
                    out["codes"][f"{k}; {scans}; {y}; {group}"] = {"value": O.ends(spread_of(x, k in LONE)), "runs": x[:, 0].tolist()}
        new = weights("the other 169")
        for k in FILES:
            v = value[k, h]
            miss = np.abs(v["usual"][:, 0] - price[0] * (1 - v["reading"][:, 0])) @ new
            out["rule"][f"{k}; {scans}"] = {"value": float(np.median(miss)), "runs": miss.tolist()}
    out["each"] = {f"{k}; {scans}; {y}": np.median(value[k, h][y][:, 0], 0).tolist() for k in FILES for scans, h in SCANS.items() for y in ("bias", "reading")}
    out["names"] = NAMES
    Path(a.out).write_text(json.dumps(out))
    print("JOINED: every gate passes", flush=True)


# --- the rules -------------------------------------------------------------------------------------------------------


def passed(g):
    return {"G1 the code files are the named ones": g["G1"]["files"] == sum(len(v) for v in FILES.values()),
            "G2 the 84 repeat the saved numbers": len(g["G2"]) == 3 * len(FILES) - 1 and all(v <= SAME for v in g["G2"].values()),
            "G3 fourteen measures in another chunk": len(g["G3"]) == len(AGAIN) and all(v <= ROUND for v in g["G3"].values()),
            "G4 shuffled people leave the bias": all(abs(g["G4"][h] - g["G4"]["nothing adjusted"]) <= CONTROL for h in ("T1", "side")),
            "G5 the true measure removes it, every family": set(g["G5"]) == set(FAMILIES) and all(v <= TRUE for v in g["G5"].values())}


def word(v, line):
    d, lo, hi = v
    clear = lo > 0 or hi < 0
    side = ", first named better" if d > 0 else ", first named worse"
    if clear and abs(d) >= line:
        return "REAL DIFFERENCE" + side
    if -line < lo and hi < line:
        return "NO DIFFERENCE THAT COUNTS"
    return "CLEAR BUT SMALL" + side if clear else "CANNOT TELL"


def settled(plain, twinned, line):
    """Question 1: (the version that is reported, why)."""
    same, move = word(plain, line) == word(twinned, line), abs(plain[0] - twinned[0])
    keeps = same and move < MOVE
    return ("standard folds" if keeps else "twin-grouped folds"), f"grouping twins {'keeps' if same else 'CHANGES'} the word and moves the gap by {move:.4f}"


def rule(path, gates, out=None):
    g = json.loads(Path(gates).read_text())
    ok = passed(g)
    f, s = lambda x: f"{x[0]:+.3f} [{x[1]:+.3f}, {x[2]:+.3f}]", lambda v: f"{max(v):.1e}"
    lines = ["GATES", f"  G2, largest distance {s(g['G2'].values())}: " + ", ".join(f"{k} {v:.0e}" for k, v in g["G2"].items()), "  G3: " + ", ".join(f"{k} {v:.1e}" for k, v in g["G3"].items()),
             "  G4: " + ", ".join(f"{k} {v:.3f}" for k, v in g["G4"].items()), "  G5, mean |bias|: " + ", ".join(f"{k} {v:.4f}" for k, v in g["G5"].items())]
    lines += [f"  {k}: {'passes' if v else 'FAILS'}" for k, v in ok.items()]
    if not all(ok.values()):
        lines.append("A GATE FAILS: NO COMPARISON IS READ")
    else:
        d = json.loads(Path(path).read_text())
        at = lambda ask, scans, y, group=COUNTS, where="answers": d[where][f"{ask}; {scans}; {y}; {group}"]
        lone = lambda ask: ASK[ask][2] or any(k in LONE for k in ASK[ask][:2])
        t = d["twins"]
        lines.append(f"\nNear-twins: {t['pairs']} pairs among {t['people']} people (5 expected), largest correlation {t['largest']:.3f}, {t['moved']} people moved")
        lines.append("\nMAIN: bias left, gentler adjustment, mean of the four family means; above 0: the first named leaves less")
        for ask, scans in MAIN:
            p, q, _ = ASK[ask]
            v = at(ask, scans, "bias")
            lines.append(f"  {ask}, {WORDS[p]} minus {WORDS[q]}, {scans}: {f(v)}  {word(v, LINE['bias'])}")
            if ask == "QUESTION 1":
                for y in LINE:
                    v, z = at(ask, scans, y), at(ask, scans, y, where="twin answers")
                    use, why = settled(v, z, LINE[y])
                    lines.append(f"     {y}, twins in one fold: {f(z)}  {word(z, LINE[y])}; {why}: REPORT THE {use.upper()}")
        lines.append("\nEVERY COMPARISON, mean of the four family means (above 0: better for the first named)")
        for ask, (p, q, _) in ASK.items():
            lines.append(f"  {ask}: {WORDS[p]} minus {WORDS[q]}")
            for scans in SCANS:
                for y in LINE:
                    v = at(ask, scans, y)
                    lines.append(f"     {scans:10s} {y:8s} {f(v)}  " + ("for this one copy, no verdict" if lone(ask) else word(v, LINE[y])))
                lines.append(f"     {scans:10s} usual adjustment, bias {f(at(ask, scans, 'usual'))}")
        lines.append("\nBY GROUP, no word: bias (gentler); reading")
        for ask in ASK:
            for scans in SCANS:
                lines.append(f"  {ask}, {scans}" + (" (for this one copy)" if lone(ask) else ""))
                lines += [f"     {group:26s} {f(at(ask, scans, 'bias', group))}; {f(at(ask, scans, 'reading', group))}" for group in GROUPS]
        lines.append("  QUESTION 1, one scan, twins in one fold")
        lines += [f"     {group:26s} {f(at('QUESTION 1', 'one scan', 'bias', group, 'twin answers'))}; {f(at('QUESTION 1', 'one scan', 'reading', group, 'twin answers'))}" for group in GROUPS]
        c = d["codes"]
        for y, title in (("bias", "BIAS LEFT BY EACH CODE, gentler"), ("usual", "BIAS LEFT, usual adjustment"), ("reading", "READING (R2)")):
            lines.append(f"\n{title}: " + "; ".join(GROUPS) + "; runs of the first column")
            if y != "reading":
                lines.append(f"  {'nothing adjusted':18s} " + " ".join(f"{x:.3f}" for x in d["nothing adjusted"].values()))
            lines += [f"  {k:5s} {scans:12s} " + " ".join(f"{c[f'{k}; {scans}; {y}; {group}']['value'][0]:.3f}" for group in GROUPS) + "  (" + ", ".join(f"{x:.3f}" for x in c[f"{k}; {scans}; {y}; {COUNTS}"]["runs"]) + ")" for k in FILES for scans in SCANS]
        lines.append(f"\nBIAS RULE, usual adjustment, the 169 new measures: mean absolute error (limit {RULE})")
        lines += [f"  {k:22s} {v['value']:.4f}  {'HOLDS' if v['value'] <= RULE else 'DOES NOT HOLD'}" + ("" if len(v["runs"]) == 3 else " (one copy)") for k, v in d["rule"].items()]
    text = "\n".join(lines) + "\n"
    if out:
        Path(out).write_text(text)
    print(text, end="", flush=True)
    return all(ok.values())


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("list")
    sub.add_parser("files").add_argument("--adni", required=True)
    w = sub.add_parser("twins")
    w.add_argument("out")
    w.add_argument("count")
    r = sub.add_parser("score")
    r.add_argument("out")
    for flag in ("--test", "--kind", "--how", "--chunk"):
        r.add_argument(flag, required=True)
    r.add_argument("--folds")
    for x in (w, r):
        for flag in B.FLAGS:
            x.add_argument(flag, required=True)
    j = sub.add_parser("join")
    j.add_argument("out")
    j.add_argument("gates")
    for flag in ("--parts", "--adni", "--twins"):
        j.add_argument(flag, required=True)
    u = sub.add_parser("rule")
    u.add_argument("result")
    u.add_argument("gates")
    u.add_argument("--out")
    a = p.parse_args()
    if a.cmd == "rule":
        raise SystemExit(0 if rule(a.result, a.gates, a.out) else 1)
    {"list": lambda a: print("\n".join(" ".join(x) for x in PARTS)), "files": files_cmd, "twins": twins_cmd, "score": score_cmd, "join": join}[a.cmd](a)


if __name__ == "__main__":
    main()
