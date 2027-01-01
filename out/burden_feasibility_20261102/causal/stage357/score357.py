"""Stage 357 (rules in causal/stage357/NOTES.md, written before this code or any result): does TwoNN stop growing with width in the new network? Nothing is trained.
The estimator, the standardisation, the people, the near-twins and the bias scorer are imported unchanged from stages 244, 262 and 347. Group results only: no subject
ID, no per-person value.

  python score357.py synth OUT.json                                                      # part A, PC
  python score357.py read OUT.json --adni DIR                                            # part B, cluster
  python score357.py list | files --adni DIR                                             # part C's parts; every code file is the named one (cluster)
  python score357.py bias OUT.npz <stage 347's flags>                                    # part C: stage 347's own command, with stage 150's codes added to its list
  python score357.py join OUT.json --parts DIR --measures F --adni DIR                   # part C, cluster
  python score357.py rule --twonn OUT.json --bias OUT.json [--out TXT]                   # the words
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

import dupcheck262 as D
import score262 as X

S244, H = X.S244, Path(__file__).resolve().parent
MORE = json.loads((H / "codes357.json").read_text())  # stage 150's codes (O), E512's, and stage 288's at step 20,000 (L)
SEED, RUNS, WIDTHS = 357, ("42", "1", "2"), (8, 16, 32, 64, 128, 256, 512)
OLD, HELD, TWINS, GATE = (32, 64, 128, 512, 1024), 396, 3, 1e-6
SUBSETS, SUBSET = 200, 314
SAME, APART = 2.0, 4.0
TRUE, DRAWS, PEOPLE = 7, 20, 393
SPLITS = ("train", "val", "test")


def twonn(x):
    return S244.twonn_rows(S244.distance_matrix(x), np.arange(len(x)))


def readings(z, paired=True):
    """Every reading of one code: z (2, people, units), standardised. t_m is left out without paired units (the autoencoder, whose ratios mean little for the same reason)."""
    side, m, e = np.concatenate([z[0], z[1]], axis=1), (z[0] + z[1]) / 2, (z[0] - z[1]) / 2
    out = {"t_1": (twonn(z[0]) + twonn(z[1])) / 2, "t_2": twonn(side), "nu": S244.ratio(m, e), "pr_m": S244.participation(m), "pr_e": S244.participation(e),
           "pr_side": S244.participation(side), "people": int(z.shape[1])}
    return {"t_m": twonn(m), **out} if paired else out


# --- the words -------------------------------------------------------------------------------------------------------


def median(v):
    return float(np.median(v))


def word_w(at):
    """Rule W on {width: the three seeds' readings}."""
    far, near = median(at[512]) - median(at[128]), median(at[512]) - median(at[256])
    if abs(far) <= SAME and abs(near) <= SAME:
        return "stops growing"
    return "keeps growing" if far >= APART and min(at[512]) > max(at[128]) else "unclear"


def word_n(a, b, apart="depends on the network"):
    """Rule N on two sets of three seeds; rule F uses it with its own words."""
    gap = abs(median(a) - median(b))
    if gap <= SAME:
        return "same reading"
    return apart if gap >= APART and (min(a) > max(b) or min(b) > max(a)) else "unclear"


def word_f(new, ae):
    """Rule F: new and ae are {"t_1": three seeds, "t_2": three seeds}."""
    words = {word_n(new[k], ae[k], "depends on the loss") for k in ("t_1", "t_2")}
    return words.pop() if len(words) == 1 else "unclear"


def word_a(at):
    """Rule A on {width: reading}."""
    level = all(abs(at[w] - TRUE) <= 1 for w in at if 10 <= w <= 32)
    return "levels off at the true number" if level and all(at[10] - at[w] >= 1 for w in (4, 5, 6)) else "does not"


# --- part A ----------------------------------------------------------------------------------------------------------


def synth_codes():
    """{label: (units, pool file)} of the codes stage 347 part A scored, from its own result files; the pool files also hold the training people's codes."""
    causal = H.parent
    arms = json.loads((causal / "stage347/tabular_rbf.json").read_text())["arms"]
    twice = {y for _, y in json.loads((causal / "stage347/result_a.json").read_text())["gates"]["twice"]}
    prefix, out = "ssl_uni_jitter_nopatch_restail_t104_causal_nofield_fixedpos_abl_codebatch_predict1_", {}
    for key, arm in arms.items():
        label = key.split(" / ")[0]
        if key.endswith(" / T1") and label not in twice:
            bundle = causal.parents[2] / arm["path"]
            if label.startswith("t"):  # converted from stage 74's pool files
                seed = label.split("_s")[1]
                pool = causal / f"stage89/pool74/{prefix}c{arm['width']}_20k{'' if seed == '42' else '_s' + seed}.npz"
            else:
                pool = causal / "pool" / bundle.name
            out[label] = (arm["width"], pool, bundle)
    return out


def synth(out):
    codes, rows = synth_codes(), {}
    rng = np.random.default_rng(SEED)
    draws = [np.sort(rng.choice(1000, PEOPLE, replace=False)) for _ in range(DRAWS)]  # the same draws for every code
    for label, (units, pool, bundle) in codes.items():
        with np.load(pool) as p, np.load(bundle) as b:
            train, test = (np.asarray(p[f"code_{s}"], dtype=np.float64) for s in ("train", "test"))
            assert train.shape == (2, 2000, units) and test.shape == (2, 1000, units), (label, train.shape, test.shape)
            assert np.array_equal(p["code_test"], np.stack([b["emb_view1"], b["emb_view2"]])), (label, "not the code stage 347 scored")
        z = X.standardize(train, test)[1]
        dist = S244.distance_matrix((z[0] + z[1]) / 2)
        rows[label] = {"units": units, "t_m": median([S244.twonn_rows(dist, d) for d in draws])}
    at = {w: [r["t_m"] for r in rows.values() if r["units"] == w] for w in sorted({r["units"] for r in rows.values()})}
    table = {w: {"codes": len(v), "median": median(v), "lowest": min(v), "highest": max(v)} for w, v in at.items()}
    word = word_a({w: v["median"] for w, v in table.items()})
    Path(out).write_text(json.dumps({"word": word, "widths": table, "codes": rows}, indent=1))
    print("width  codes  median  lowest  highest")
    for w, v in table.items():
        print(f"{w:5d}  {v['codes']:5d}  {v['median']:6.2f}  {v['lowest']:6.2f}  {v['highest']:7.2f}")
    print("RULE A:", word.upper())


# --- part B ----------------------------------------------------------------------------------------------------------


def files_347():
    return json.loads((H.parent / "stage347" / "codes347.json").read_text())


def load(path, keep, first):
    """(2, kept held-out people, units), each view standardised on the kept training people, and every person's ID by split (in memory only)."""
    with np.load(path) as d:
        ids = {s: d[f"ids_{s}"].astype(str) for s in SPLITS}
        if first is not None and not all(np.array_equal(ids[s], first[s]) for s in SPLITS):
            raise SystemExit(f"GATE FAILS, nothing is read: {path} holds other people or another order")
        kept = {s: np.array([i in keep for i in ids[s]]) for s in SPLITS}
        fit, val, test = (np.asarray(d[f"code_{s}"], dtype=np.float64)[:, kept[s]] for s in SPLITS)
    return X.standardize(fit, np.concatenate([val, test], axis=1))[1], ids


def twins(z):
    """The rows stage 262's check B leaves out: all but the first person of each group of near-twins."""
    nn, r1, r2 = D.neighbours((z[0] + z[1]) / 2)
    root = D.components(len(nn), [(int(i), int(nn[i])) for i in np.where(r2 / r1 >= D.CLOSE)[0]])
    return np.where(root != np.arange(len(nn)))[0]


def read(out, adni):
    adni, files = Path(adni), {**files_347(), **MORE}
    keep = X.AP.same_visit_subjects(adni / X.MANIFEST, adni / X.ANCHORS)
    saved = json.loads((adni / "stage262" / "bank.json").read_text())["codes"]
    z, first = load(adni / files["O512"]["42"]["file"], keep, None)
    if z.shape[1] != HELD:
        raise SystemExit(f"GATE FAILS, nothing is read: {z.shape[1]} kept held-out people, not {HELD}")
    left_out = [twins(load(adni / files["O512"][s]["file"], keep, first)[0]) for s in RUNS]
    if len(left_out[0]) != TWINS or any(not np.array_equal(left_out[0], x) for x in left_out[1:]):
        raise SystemExit(f"STOP: stage 150's three 512-unit codes leave out other people ({[len(x) for x in left_out]} left out)")
    rows = np.setdiff1d(np.arange(HELD), left_out[0])
    codes, gate, dist = {}, {}, {}
    for kind, runs in files.items():
        for s in RUNS:
            v = runs[s]
            z, _ = load(adni / v["file"], keep, first)
            assert z.shape[2] == v["units"], (kind, s, "another width")
            z = z[:, rows]
            codes.setdefault(kind, {})[s] = r = readings(z, paired=kind[0] != "A")
            if kind in ("C512", "C128"):
                dist[kind, s] = S244.distance_matrix((z[0] + z[1]) / 2)
            if kind[0] in "OE":
                old = saved[f"{'c' + kind[1:] if kind[0] == 'O' else kind}_s{s}"]["held_out"]["t_m_without"]
                gate[f"{kind}_s{s}"] = abs(old - r["t_m"])
            print(f"READ {kind} seed {s}", flush=True)
    rng, diffs = np.random.default_rng(SEED), []
    for _ in range(SUBSETS):
        sub = np.sort(rng.choice(len(rows), SUBSET, replace=False))
        a, b = (median([S244.twonn_rows(dist[k, s], sub) for s in RUNS]) for k in ("C512", "C128"))
        diffs.append(a - b)
    Path(out).write_text(json.dumps({"people": len(rows), "gate": gate, "codes": codes, "subsets": diffs}, indent=1))
    print("TWONN READ", len(gate), "codes in the gate, largest difference", f"{max(max(gate.values()), 1e-12):.1e}", flush=True)


def twonn_lines(d):
    """(did the gate pass, the lines)."""
    ok = len(d["gate"]) == 18 and max(d["gate"].values()) <= GATE
    lines = [f"Gate: stage 150's 15 codes and E512's three repeat stage 262's readings; largest difference {max(max(d['gate'].values()), 1e-12):.1e}; every code holds the same {d['people']} people in the same order: "
             + ("PASSES" if ok else "FAILS, nothing is read")]
    if not ok:
        return ok, lines
    seeds = lambda kind, key: [d["codes"][kind][s][key] for s in RUNS]
    show = lambda v: f"{median(v):6.2f} ({', '.join(f'{x:.2f}' for x in v)})"
    new = {w: seeds(f"C{w}", "t_m") for w in WIDTHS}
    lines.append("\nRULE W. New contrastive codes, t_m: median (seeds 42, 1, 2)")
    lines += [f"  {w:4d} units {show(v)}" for w, v in new.items()]
    lines.append(f"  512 against 128: {median(new[512]) - median(new[128]):+.2f}; 512 against 256: {median(new[512]) - median(new[256]):+.2f}: {word_w(new).upper()}")
    old = seeds("O512", "t_m")
    lines.append(f"\nRULE N. 512 units, t_m: new {show(new[512])}; old {show(old)}; difference {median(new[512]) - median(old):+.2f}: {word_n(new[512], old).upper()}")
    both = {f: {k: seeds(f"{f}512", k) for k in ("t_1", "t_2")} for f in "CA"}
    lines.append("\nRULE F. 512 units, contrastive against autoencoder")
    lines += [f"  {k}: {show(both['C'][k])}; {show(both['A'][k])}; difference {median(both['C'][k]) - median(both['A'][k]):+.2f}: {word_n(both['C'][k], both['A'][k], 'depends on the loss')}" for k in ("t_1", "t_2")]
    lines.append(f"  both together: {word_f(both['C'], both['A']).upper()}")
    ae = {w: seeds(f"A{w}", "t_1") for w in WIDTHS}
    lines.append("\nDescribed. The autoencoder's t_1 over width: " + "; ".join(f"{w} units {median(v):.2f}" for w, v in ae.items()) + f": {word_w(ae)}")
    late = {w: seeds(f"L{w}", "t_m") for w in WIDTHS}
    lines.append("The contrastive codes at step 20,000, t_m: " + "; ".join(f"{w} units {median(v):.2f}" for w, v in late.items()) + f"; 512 against 128 {median(late[512]) - median(late[128]):+.2f}")
    s = np.array(d["subsets"])
    lines.append(f"512 against 128 units on {len(s)} random subsets of {SUBSET} people: median {np.median(s):+.2f}, SD {s.std(ddof=1):.2f}, 2.5 to 97.5% {np.quantile(s, .025):+.2f} to {np.quantile(s, .975):+.2f}; within ±2 in {(np.abs(s) <= SAME).mean():.0%}, 4 or more in {(s >= APART).mean():.0%}")
    lines.append("\nEvery code (C new contrastive at its stopping point, L the same at step 20,000, A autoencoder, O stage 150's, E512 stage 262's): t_m; t_1; t_2; disagreement ratio; participation ratio of m, of the disagreement, of both scans side by side. The autoencoder's units are not paired, so its ratios of m and of the disagreement mean little")
    f = lambda r, k, n=2: f"{r[k]:.{n}f}" if k in r else "not read"
    lines += [f"  {kind:5s} seed {s:2s} {f(r, 't_m')}; {f(r, 't_1')}; {f(r, 't_2')}; {f(r, 'nu', 3)}; {f(r, 'pr_m')}; {f(r, 'pr_e')}; {f(r, 'pr_side')}" for kind, runs in d["codes"].items() for s, r in runs.items()]
    return ok, lines


# --- part C ----------------------------------------------------------------------------------------------------------


def stage347():
    """Stage 347's scorer with stage 150's codes added to its list of files. Nothing else in it changes."""
    import widths347 as W

    W.FILES.update({f"O{w}": {s: {**MORE[f"O{w}"][s], "want_step": MORE[f"O{w}"][s]["step"]} for s in RUNS} for w in OLD})
    return W


def kinds(W):
    """Stage 150's codes, and what stage 347's gates need: its own 512-unit contrastive codes and the shuffled control."""
    return [(k, h) for k in (*(f"O{w}" for w in OLD), "C512", W.SHUFFLED) for h in ("T1", "FLAIR", "side", "average")]


def join(a):
    """Stage 347's join for one family of codes, against its own 512 units."""
    W, parts, adni = stage347(), Path(a.parts), Path(a.adni)
    P, Q, M, ends, middle = W.P, W.Q, W.M, W.ends, W.middle
    order = W.F.measures_of(a.measures)
    got = {(k, h): Q.load_parts(parts, f"{k}_{h}") for k, h in kinds(W)}
    assert all(set(v) == set(order) for v in got.values()), "a part is missing"
    stack = lambda rows, key: np.stack([rows[x][key] for x in order], -1)
    bias, unread = (P.with_one({k: stack(v, key) for k, v in got.items()}) for key in ("bias", "unread"))
    old = {k: Q.load_parts(adni / f / "parts", stem) for k, (f, stem) in W.SAVED.items() if k[0] == "C512"}
    far = lambda p, q: float(np.abs(p - q).max())
    price = stack(old["C512", "T1"], "price")
    out = {"measures": len(order), "whole": float(price[0].mean()), "nothing adjusted": ends(price.mean(-1)),
           "gate": {"nothing adjusted": max(far(stack(v, "price"), price) for v in got.values()),
                    **{f"512 units, {key}": max(far(np.sort(stack(v, key), 0), np.sort(stack(got[k], key), 0)) for k, v in old.items()) for key in ("bias", "unread")}},
           "control": {h: {w: float(middle(bias[W.SHUFFLED, h][:, j].mean(-1))[0]) for j, w in enumerate(W.WAYS)} for h in ("T1", "FLAIR", "side", "average")}, "codes": {}, "against 512": {}}
    for w in OLD:
        for scans, h in (("one scan", "one"), ("both scans", W.BOTH["C"]), ("both, side by side", "side"), ("T1 alone", "T1"), ("FLAIR alone", "FLAIR")):
            row = {"read": ends(1 - middle(unread[f"O{w}", h].mean(-1)))}
            for way in ("as now", W.GENTLE):
                x, r = (bias[f"O{u}", h][:, W.WAYS.index(way)] for u in (w, 512))
                row[way] = {"bias": ends(middle(x.mean(-1)))}
                if w != 512:
                    out["against 512"][f"{scans}; {w}; {way}"] = {"delta": ends(middle(x.mean(-1)) - middle(r.mean(-1))), "pairs": (x[:, None, 0].mean(-1) - r[None, :, 0].mean(-1)).ravel().tolist(),
                                                                  "higher in": int((middle(x)[0] > middle(r)[0]).sum())}
            out["codes"][f"{scans}; {w}"] = row
    Path(a.out).write_text(json.dumps(out, default=float, indent=1))
    print("JOINED", out["gate"], flush=True)


def bias_lines(d):
    W = stage347()
    M, s, f = W.M, lambda x: f"{x[0]:+.3f} [{x[1]:+.3f}, {x[2]:+.3f}]", lambda x: f"{x[0]:.3f} [{x[1]:.3f}, {x[2]:.3f}]"
    g = d["gate"]
    ok = g["nothing adjusted"] <= M.SAME and g["512 units, bias"] <= M.NEAR and g["512 units, unread"] <= M.NEAR
    fair = all(abs(c[w] - d["whole"]) <= M.CONTROL for c in d["control"].values() for w in ("as now", W.GENTLE))
    lines = ["Gates, stage 347's: against the saved results " + ", ".join(f"{k} {max(v, 1e-12):.1e}" for k, v in g.items()) + (": PASS" if ok else ": FAIL, nothing is read"),
             "Control, a code that knows nothing (gentler): " + "; ".join(f"{h} {c[W.GENTLE]:.3f}" for h, c in d["control"].items()) + f"; with nothing adjusted {f(d['nothing adjusted'])}" + (": PASSES" if fair else ": FAILS, nothing is read")]
    if ok and fair:
        lines.append(f"\nPART C. The older network (stage 150), gentler adjustment, mean of {d['measures']} measures: bias left; against its own 512 units; range over the nine pairs of runs; measures with more bias")
        for scans in ("one scan", "both scans"):
            for w in reversed(OLD):
                line = f"  {scans:10s} {w:4d} units {f(d['codes'][f'{scans}; {w}'][W.GENTLE]['bias'])}"
                if w != 512:
                    v = d["against 512"][f"{scans}; {w}; {W.GENTLE}"]
                    said = W.word(v)
                    line += f"; {s(v['delta'])}; {min(v['pairs']):+.3f} to {max(v['pairs']):+.3f}; {v['higher in']}: {said.upper() if w == 1024 else said + ' (described)'}"
                lines.append(line)
        lines.append("\nShown beside. Bias, usual adjustment; bias, gentler; R2 of the measures")
        lines += [f"  {k:26s} {f(v['as now']['bias'])}; {f(v[W.GENTLE]['bias'])}; {f(v['read'])}" for k, v in d["codes"].items()]
        lines.append("\nAgainst 512 units, every reading and both adjustments, described")
        lines += [f"  {k:40s} {s(v['delta'])}: {W.word(v)}" for k, v in d["against 512"].items()]
    return ok and fair, lines


# --- commands --------------------------------------------------------------------------------------------------------


def rule(a):
    lines = []
    for head, path, make in (("PART B. TwoNN", a.twonn, twonn_lines), ("PART C. Bias above 512 units", a.bias, bias_lines)):
        lines += [f"=== {head}", *make(json.loads(Path(path).read_text()))[1], ""]
    text = "\n".join(lines)
    if a.out:
        Path(a.out).write_text(text)
    print(text, end="")


def files_cmd(a):
    every = {**files_347(), **MORE}
    for kind, runs in every.items():
        for s, v in runs.items():
            if hashlib.sha256((Path(a.adni) / v["file"]).read_bytes()).hexdigest()[:12] != v["sha"]:
                raise SystemExit(f"{kind}, run {s}: {v['file']} is not the checked {v['sha']}")
    print("FILES", sum(len(v) for v in every.values()), "code files are the named ones", flush=True)


def main():
    if sys.argv[1:2] == ["bias"]:
        return stage347().main()
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    for name, flags in (("synth", ()), ("read", ("--adni",)), ("join", ("--parts", "--measures", "--adni"))):
        c = sub.add_parser(name)
        c.add_argument("out")
        for flag in flags:
            c.add_argument(flag, required=True)
    sub.add_parser("list")
    sub.add_parser("files").add_argument("--adni", required=True)
    r = sub.add_parser("rule")
    for flag in ("--twonn", "--bias"):
        r.add_argument(flag, required=True)
    r.add_argument("--out")
    a = p.parse_args()
    {"synth": lambda a: synth(a.out), "read": lambda a: read(a.out, a.adni), "join": join, "files": files_cmd, "rule": rule,
     "list": lambda a: print("\n".join(f"{k} {h} {i}/6" for k, h in kinds(stage347()) for i in range(6)))}[a.cmd](a)


if __name__ == "__main__":
    main()
