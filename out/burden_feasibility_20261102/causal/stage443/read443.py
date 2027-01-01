"""Stage 443, the job without a graphics card (rules: causal/stage443/NOTES.md). Nothing is trained.

  python read443.py arms O --adni A --set 9|12|15 --jobs J       # gates T (same start), R1, R2; the readings
  python read443.py result O --adni A --set N                    # draws.npz, result.json, rule.txt: the answers; measures.csv
  python read443.py bias O --adni A --set N --jobs J             # described: bias left
  python read443.py biasresult O --adni A --set N                # gate B1; bias_draws.npz, bias.json, bias.txt, plot.json

Reader, folds, people, measures and resamples are stage 406's; the reading of one code is stage 420's program (read420.py, imported). All codes at 1 mm, step 20,000.
Names: {kind}{size}x{seed}; kinds n small T1-FLAIR matches, s one match, q plain autoencoder; kn and ks: the 1,024-number codes cut to their 512 main patterns.
Files with one row a person stay in O on the cluster.
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

import read384 as Q
import read406 as X
import read415 as P
import read420 as B

SEEDS, HOWS, MAIN, OWN = P.SEEDS, P.HOWS, P.MAIN, P.OWN
SETS = {9: (256, 512, 1024), 12: (64, 256, 512, 1024), 15: (64, 128, 256, 512, 1024)}  # the sizes with small matches
ONE, AUTO = (64, 128, 256, 512, 1024), (64, 128, 256, 512)
WORDS = {"n": "small matches", "s": "one match", "q": "autoencoder", "kn": "small matches, cut", "ks": "one match, cut"}
NAME = "adni_n4_192_codebatch_predict0_{}c{}_20k_j3_{}5_scanonly_s{}"
LOSS = {"n": ("small256w4_", "aeenc"), "s": ("", "aeenc"), "q": ("", "aerecon")}
OLD = {f"{k}512x{s}": f"{f}/exports/{NAME.format(LOSS[k][0], 512, LOSS[k][1], s)}_step{end}.npz" for k, f, end in (("n", "stage421", "20000"), ("s", "stage276", "20k"), ("q", "stage344", "20000")) for s in SEEDS}
THERE = {f"{k}512x{s}": f"{o}{s}" for k, o in (("n", "n"), ("s", "c"), ("q", "a")) for s in SEEDS}  # their names in stage 421
CUT = {f"k{k}1024x{s}": f"{k}1024x{s}" for k in "ns" for s in SEEDS}
LINE, KEEP, START, PATTERNS = .015, 1e-4, .002, 512
f3, over, put = B.f3, B.over, B.put


def run_of(name):
    kind, size, seed = name[0], *name[1:].split("x")
    return NAME.format(LOSS[kind][0], size, LOSS[kind][1], seed)


def arms_of(which):
    """{arm: size} of the set, without the cut codes."""
    return {f"{k}{c}": c for k, sizes in (("n", SETS[which]), ("s", ONE), ("q", AUTO)) for c in sizes}


def new_of(which):
    """{name: file} of the codes that no older stage has read: this stage's networks, and the saved ones written out again."""
    return {f"{k}x{s}": f"stage443/{'saved' if k[0] == 'q' or k[0] == 's' and c < 512 else 'exports'}/{run_of(f'{k}x{s}')}_step20000.npz" for k, c in arms_of(which).items() if c != 512 for s in SEEDS}


def cut(x, n_train):
    """(2, people, 1,024) -> (2, people, 512): the 512 main patterns of each scan's code among the training people, turned so that each new number is an equal mix of all of them."""
    from scipy.linalg import hadamard

    out = []
    for z in x.astype(np.float64):
        z = (z - z[:n_train].mean(0)) / (z[:n_train].std(0) + 1e-12)
        _, _, vt = np.linalg.svd(z[:n_train], full_matrices=False)
        out.append(z @ vt[:PATTERNS].T @ hadamard(PATTERNS) / PATTERNS**.5)
    return np.stack(out)


def codes(O, A, files):
    who = np.load(A / "stage384/ids.npy").astype(str)
    if not (O / "ids.npy").exists():
        np.save(O / "ids.npy", who)
    X.people(O, A)
    (O / "parts").mkdir(exist_ok=True)
    n_train = int(np.load(O / "bias_run/local/people.npz")["n_train"])
    for name, f in files.items():
        x, ids = Q.code_file(A / f)
        meta = json.loads(str(np.load(A / f)["meta"]))
        if x.shape != (2, len(who), int(name[1:].split("x")[0])) or not np.array_equal(np.concatenate(ids), who) or not np.isfinite(x).all() or meta["step"] != 20000 or not meta["run"].startswith(f.split("/")[-1][:-4]) or len(ids[0]) != n_train:
            raise SystemExit(f"R1 FAILS: {name} is not the expected code")
        put(O / f"{name}.npz", code=x)
        if f"k{name}" in CUT:
            put(O / f"k{name}.npz", code=cut(x, n_train))


def matching(A, which):
    """{arm: per seed: held-out loss before and after training, how many of 550 searches miss}, from the trainers' reports. Gate T: the two kinds of one size and seed start alike."""
    out = {}
    for k in arms_of(which):
        if k[0] != "q":
            rows = [json.loads((A / "runs" / run_of(f"{k}x{s}") / "report.json").read_text())["history"] for s in SEEDS]
            if any((r[0]["step"], r[-1]["step"]) != (0, 20000) for r in rows):
                raise SystemExit(f"T FAILS: {k} was not trained from step 0 to 20,000")
            out[k] = {"start": [r[0]["heldout"]["heldout_loss"] for r in rows], "loss": [r[-1]["heldout"]["heldout_loss"] for r in rows], "missed of 550": [round((1 - r[-1]["heldout"]["top1"]["mean"]) * 550) for r in rows]}
    far = max(abs(x - y) for c in SETS[which] for x, y in zip(out[f"n{c}"]["start"], out[f"s{c}"]["start"]))
    if not far <= START:
        raise SystemExit(f"T FAILS: the two kinds of one size and seed start {far:.4f} apart")
    return out, far


def arms(a):
    O, A, NEW = a.o, a.adni, new_of(a.set)
    _, start = matching(A, a.set)
    codes(O, A, OLD | NEW)
    if not np.array_equal(np.load(A / "stage421/ids.npy").astype(str), np.load(O / "ids.npy").astype(str)):
        raise SystemExit("R1 FAILS: stage 421 holds other people, or another order")
    B.go(a, [(B.read, O, [n], HOWS, True) for n in OLD])
    far = max(float(np.abs(np.load(O / f"parts/{n}.npz")[h] - np.load(A / f"stage421/parts/{o}.npz")[h]).max()) for n, o in THERE.items() for h in HOWS)
    (O / "gate.json").write_text(json.dumps({"R2, largest distance to stage 421 of a measure in a resample": far, "T, largest difference of a start": start, "set": a.set, "passes": far <= KEEP}))
    if not far <= KEEP:
        raise SystemExit(f"R2 FAILS: stage 421's readings do not come out again: {far:.1e}")
    B.go(a, [(B.read, O, [n], HOWS, True) for n in NEW] + [(B.read, O, [n], HOWS) for n in CUT])
    print(f"ARMS {len(OLD) + len(NEW) + len(CUT)}, gate R2 {far:.1e}", flush=True)


def word1(gain, pairs, more):
    """Rule 1 of NOTES.md: gain of small matches from 256 to 1,024, its three copies, and that gain minus the one-match network's."""
    if gain[0] >= LINE and gain[1] > 0 and min(pairs) > 0 and more[1] > 0:
        return "MORE ROOM HELPS ONCE THE TASK ASKS FOR MORE"
    return "IT DOESN'T" if gain[2] < LINE else "CAN'T TELL"


def word2(lead):
    return "HELPS AT THIS SIZE" if lead[0] >= LINE and lead[1] > 0 else "not shown at this size"


def measures(O, arms, bias=None):
    """measures.csv: for each of the 253 measures the reading (and bias left) of each arm, mean of the three copies. Group results."""
    import all371 as M

    table = {k: np.mean([1 - np.load(O / f"parts/{k}x{s}.npz")["side"][0, :253] for s in SEEDS], 0) for k in arms}
    table |= {f"bias {k}": np.mean([bias[f"{k}x{s}"]["bias"][0] for s in SEEDS], 0) for k in arms if bias and f"{k}x42" in bias}
    with open(O / "measures.csv", "w", newline="") as f:
        out = csv.writer(f)
        out.writerow(["ADNI name", *table])
        out.writerows([n, *(f"{v[i]:.4f}" for v in table.values())] for i, n in enumerate(M.NAMES))


def result(a):
    O, (names, w), ARMS, SIZES = a.o, P.groups_of(), [*arms_of(a.set), "kn1024", "ks1024"], SETS[a.set]
    gate = json.loads((O / "gate.json").read_text())
    if not gate["passes"] or gate["set"] != a.set:
        raise SystemExit("R2 FAILS")
    at = names.index(MAIN)
    arrays = {f"{k}_{how}": B.table(O, [f"{k}x{s}" for s in SEEDS], w, how) for k in ARMS for how in HOWS}
    if not all(np.isfinite(x).all() for x in arrays.values()):
        raise SystemExit("R3 FAILS")
    many = lambda x: {n: over(x[:, :, i]) for i, n in enumerate(names)} | {"pairs": x[:, 0, at].tolist()}
    side = lambda k: arrays[f"{k}_side"]
    gain = {k: side(f"{k}1024") - side(f"{k}256") for k in "ns"}
    gaps = {"small matches, 1,024 minus 256": gain["n"], "one match, 1,024 minus 256": gain["s"], "gain of small matches minus gain of one match, 256 to 1,024": gain["n"] - gain["s"]}
    gaps |= {f"small matches minus one match, {c}": side(f"n{c}") - side(f"s{c}") for c in SIZES}
    gaps |= {f"{WORDS[k]}, {d} minus {c}": side(f"{k}{d}") - side(f"{k}{c}") for k, sizes in (("n", SIZES), ("s", ONE), ("q", AUTO)) for c, d in zip(sizes, sizes[1:])}
    gaps |= {f"{WORDS[k]}, 1,024 cut to 512 patterns, minus {label}": side(f"k{k}1024") - side(f"{k}{c}") for k in "ns" for c, label in ((1024, "uncut"), (512, "512 numbers"), (256, "256 numbers"))}
    gaps |= {f"{WORDS[k]} minus the autoencoder, {c}": side(f"{k}{c}") - side(f"q{c}") for k, sizes in (("n", SIZES), ("s", ONE)) for c in sizes if c in AUTO}
    out = {"set": a.set, "gate": gate, "matching": matching(a.adni, a.set)[0], "gaps": {k: many(x) for k, x in gaps.items()}}
    g = out["gaps"]
    one, more = g["small matches, 1,024 minus 256"], g["gain of small matches minus gain of one match, 256 to 1,024"]
    out["answer"] = word1(one[MAIN], one["pairs"], more[MAIN])
    out["at each size"] = {str(c): word2(g[f"small matches minus one match, {c}"][MAIN]) for c in SIZES}
    out["arms"] = {k: {n: over(x[:, :, i]) for i, n in enumerate(names)} | {"copies": x[:, 0, at].tolist()} for k, x in arrays.items()}
    row = lambda v: " ".join(f"{x:+.4f}" for x in v["pairs"])
    lines = [f"RULE 1: {out['answer']}; small matches 1,024 minus 256 {f3(one[MAIN])}, pairs {row(one)}; more than one match's gain by {f3(more[MAIN])}, pairs {row(more)}"]
    lines += [f"RULE 2, {c}: {v}; {f3(g[f'small matches minus one match, {c}'][MAIN])}, pairs {row(g[f'small matches minus one match, {c}'])}" for c, v in out["at each size"].items()]
    lines += ["", "ARMS (n small matches, s one match, q autoencoder, k cut to 512 patterns): " + "; ".join(names)]
    lines += [f"  {k:12s} " + " ".join(f"{v[n][0]:.3f}" for n in names) + "  copies " + " ".join(f"{x:.3f}" for x in v["copies"]) for k, v in out["arms"].items()]
    lines += ["", "GAPS"] + [f"  {k}: " + "; ".join(f"{n} {f3(v[n])}" for n in names) + f"; pairs {row(v)}" for k, v in g.items()]
    lines += ["", "MATCHING (of 550 searches; copies 42, 1, 2)"] + [f"  {k:6s} missed {v['missed of 550']}, loss " + " ".join(f"{x:.4f}" for x in v["loss"]) for k, v in out["matching"].items()]
    measures(O, ARMS)
    np.savez(O / "draws.npz", groups=np.array(names), seeds=np.array(SEEDS), **arrays)
    (O / "result.json").write_text(json.dumps(out, indent=1))
    (O / "rule.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines) + "\nRESULT " + out["answer"], flush=True)


def bias(a):
    (a.o / "bias_run/bias").mkdir(parents=True, exist_ok=True)
    B.go(a, [(X.bias_one, a.o, n) for n in (*OLD, *new_of(a.set))])
    print("BIAS", len(OLD) + len(new_of(a.set)), flush=True)


OUT = ('ST147SV', 'ST149SV', 'ST148SV', 'ST154SV', 'ST28SA', 'ST152SV', 'ST153SV', 'ST155SV')


def halved(raw, arm):
    """Stage 395's count: of 245 measures (the eight of OUT are not in its list), those whose bias left (gentler) is at most half of that with nothing adjusted."""
    import all371 as M

    keep = np.array([i for i, n in enumerate(M.NAMES) if n not in OUT])
    if len(keep) != 245:
        raise SystemExit(f"{len(keep)} measures are counted, not 245")
    x, p = [raw[f"{arm}x{s}"]["bias"][0][keep] for s in SEEDS], raw[f"{arm}x{SEEDS[0]}"]["price"][0][keep]
    return {"middle of the copies": int((np.median(x, 0) <= p / 2).sum()), "each copy": [int((y <= p / 2).sum()) for y in x]}


def biasresult(a):
    O, g, NEW, ARMS, SIZES = a.o, Q.groups(), new_of(a.set), [*arms_of(a.set), "kn1024", "ks1024"], SETS[a.set]
    names, w = list(g), np.stack(list(g.values()), axis=1)
    raw = {n: np.load(O / f"bias_run/bias/{n}_0_side.npz") for n in (*OLD, *NEW)}
    for n in raw:
        B.two_scans(O, raw[n], n)  # the bias is from both scans
    first = raw[f"s512x{SEEDS[0]}"]
    far = max(float(np.abs(raw[n][k] - np.load(a.adni / f"stage421/bias_run/bias/{b}_0_side.npz")[k]).max()) for n, b in THERE.items() for k in ("bias", "usual"))
    if not far <= Q.KEEP_BIAS or max(np.abs(x["price"] - first["price"]).max() for x in raw.values()) > 1e-9:
        raise SystemExit(f"B1 FAILS: the bias of the 512-number codes does not come out again ({far:.1e}), or the studies differ")
    kinds = [k for k in ARMS if not k.startswith("k")]
    arrays = {f"{k}_{key}": np.stack([raw[f"{k}x{s}"][key] @ w for s in SEEDS]) for k in kinds for key in ("bias", "usual")}
    if not all(np.isfinite(x).all() for x in arrays.values()):
        raise SystemExit("B2 FAILS: not finite")
    np.savez(O / "bias_draws.npz", groups=np.array(names), seeds=np.array(SEEDS), **arrays)
    at = names.index(MAIN)
    many = lambda x: {n: over(x[:, :, i]) for i, n in enumerate(names)} | {"pairs": x[:, 0, at].tolist()}
    out = {"gate B1, largest distance to stage 421": far, "nothing adjusted": float(first["price"][0] @ w[:, at]), "less bias": {}, "arms": {k: many(x) for k, x in arrays.items()}, "halved, of 245": {k: halved(raw, k) for k in kinds}}
    lines = [f"nothing adjusted {out['nothing adjusted']:.3f}; gate B1 {far:.1e}; above 0: the first leaves less"]
    for key, label in (("bias", "gentler adjustment"), ("usual", "usual adjustment")):
        pairs = [(f"n{c}", f"s{c}") for c in SIZES] + [(f"{k}1024", f"{k}256") for k in "ns"] + [(f"{k}{c}", f"q{c}") for k, sizes in (("n", SIZES), ("s", ONE)) for c in sizes if c in AUTO]
        for one, two in pairs:
            v = out["less bias"][f"{label}; {one} against {two}"] = many(arrays[f"{two}_{key}"] - arrays[f"{one}_{key}"])
            lines.append(f"  {label}; {one} against {two}: {f3(v[MAIN])}; pairs " + " ".join(f"{y:+.4f}" for y in v["pairs"]))
        x = (arrays[f"n256_{key}"] - arrays[f"n1024_{key}"]) - (arrays[f"s256_{key}"] - arrays[f"s1024_{key}"])
        v = out["less bias"][f"{label}; what 1,024 instead of 256 saves, small matches minus one match"] = many(x)
        lines.append(f"  {label}; what 1,024 instead of 256 saves, small matches minus one match: {f3(v[MAIN])}")
    lines += [f"  {k}: {f3(v[MAIN])}" for k, v in out["arms"].items()] + [f"  halved of 245, {k}: {v['middle of the copies']} {v['each copy']}" for k, v in out["halved, of 245"].items()]
    read = json.loads((O / "result.json").read_text())["arms"]
    plot = [{"kind": WORDS[k.rstrip("0123456789")], "numbers a scan": int(k.lstrip("nsqk")), "reading": read[f"{k}_side"][MAIN], "copies": read[f"{k}_side"]["copies"], "lesion load": read[f"{k}_side"].get("lesion load"),
             **({"bias left, gentler": out["arms"][f"{k}_bias"][MAIN], "bias left, usual": out["arms"][f"{k}_usual"][MAIN], "halved of 245": out["halved, of 245"][k]["middle of the copies"]} if k in kinds else {})} for k in ARMS]
    measures(O, ARMS, raw)
    (O / "plot.json").write_text(json.dumps(plot, indent=1))
    (O / "bias.json").write_text(json.dumps(out, indent=1))
    (O / "bias.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines) + "\nBIAS RESULT", flush=True)


if __name__ == "__main__":
    import read443 as me  # so that workers load these functions by name

    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=("arms", "result", "bias", "biasresult"))
    p.add_argument("o", type=Path)
    p.add_argument("--adni", type=Path, required=True)
    p.add_argument("--set", type=int, choices=(9, 12, 15), required=True)
    p.add_argument("--jobs", type=int, default=8)
    a = p.parse_args()
    getattr(me, a.cmd)(a)
