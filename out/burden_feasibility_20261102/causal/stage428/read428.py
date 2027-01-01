"""Stage 428, the job without a graphics card (rules: causal/stage428/NOTES.md). Nothing is trained.

  python read428.py arms O --adni A --jobs J       # gates T (same start), R1, R2; the readings
  python read428.py result O --adni A              # draws.npz, result.json, rule.txt: the answers
  python read428.py bias O --adni A --jobs J       # described: bias left
  python read428.py biasresult O --adni A          # gate B1; bias_draws.npz, bias.json, bias.txt, plot.json

Reader, folds, people, measures and resamples are stage 406's; the reading of one code is stage 420's program (read420.py, imported). All codes at 2 mm, step 20,000.
Names: {kind}{size}x{seed}; kinds n small T1-FLAIR matches, s one match, q plain autoencoder (512 only); kn and ks: the 1,024-number codes cut to their 512 main patterns.
Files with one row a person stay in O on the cluster.
"""
import argparse
import json
from pathlib import Path

import numpy as np

import read384 as Q
import read406 as X
import read415 as P
import read420 as B

SEEDS, HOWS, MAIN, OWN, SIZES = P.SEEDS, P.HOWS, P.MAIN, P.OWN, (64, 128, 256, 512, 1024)
WORDS = {"n": "small matches", "s": "one match", "q": "autoencoder", "kn": "small matches, cut", "ks": "one match, cut"}
RUN = "stage428/exports/adni_n4_96_codebatch_predict0_{}c{}_20k_j1p5_aeenc_scanonly_s{}_step20000.npz"
OLD = {f"{k}512x{s}": P.FILES[f"{o}e{s}"] for k, o in (("n", "m"), ("s", "s"), ("q", "q")) for s in SEEDS}
NEW = {f"{k}{c}x{s}": RUN.format(name, c, s) for c in SIZES if c != 512 for k, name in (("n", "small256w4_"), ("s", "")) for s in SEEDS}
CUT = {f"k{k}1024x{s}": f"{k}1024x{s}" for k in "ns" for s in SEEDS}
ARMS = [*(f"{k}{c}" for k in "ns" for c in SIZES), "q512", "kn1024", "ks1024"]
MAPPED = {f"{k}512x{s}": (("stage420", f"both_m{s}") if k == "n" else ("stage415", f"{k}e{s}")) for k in "nsq" for s in SEEDS}  # where the bias of the 512-number codes stands
LINE, KEEP, START, PATTERNS = .015, 1e-4, .002, 512
f3, over, put = B.f3, B.over, B.put


def size_of(name):
    return int(name.split("x")[0].lstrip("nsqk"))


def cut(x, n_train):
    """(2, people, 1,024) -> (2, people, 512): the 512 main patterns of each scan's code among the training people, turned so that each new number is an equal mix of all of them."""
    from scipy.linalg import hadamard

    out = []
    for z in x.astype(np.float64):
        z = (z - z[:n_train].mean(0)) / (z[:n_train].std(0) + 1e-12)
        _, _, vt = np.linalg.svd(z[:n_train], full_matrices=False)
        out.append(z @ vt[:PATTERNS].T @ hadamard(PATTERNS) / PATTERNS**.5)
    return np.stack(out)


def codes(O, A):
    who = np.load(A / "stage384/ids.npy").astype(str)
    if not (O / "ids.npy").exists():
        np.save(O / "ids.npy", who)
    X.people(O, A)
    (O / "parts").mkdir(exist_ok=True)
    n_train = int(np.load(O / "bias_run/local/people.npz")["n_train"])
    for name, f in {**OLD, **NEW}.items():
        x, ids = Q.code_file(A / f)
        meta = json.loads(str(np.load(A / f)["meta"]))
        if x.shape != (2, len(who), size_of(name)) or not np.array_equal(np.concatenate(ids), who) or not np.isfinite(x).all() or meta["step"] != 20000 or not meta["run"].startswith(f.split("/")[-1][:-4]) or len(ids[0]) != n_train:
            raise SystemExit(f"R1 FAILS: {name} is not the expected code")
        put(O / f"{name}.npz", code=x)
        if f"k{name}" in CUT:
            put(O / f"k{name}.npz", code=cut(x, n_train))


def starts(O):
    """Gate T: the two kinds of one size and seed start alike."""
    far = 0.0
    for c in SIZES:
        if c != 512:
            for s in SEEDS:
                one, small = (json.loads((O / f"curves/{k}_c{c}_s{s}.json").read_text())["curve"][0]["heldout_loss"] for k in ("one", "small"))
                far = max(far, abs(one - small))
    if not far <= START:
        raise SystemExit(f"T FAILS: the two kinds of one size and seed start {far:.4f} apart")
    return far


def arms(a):
    O, A = a.o, a.adni
    start = starts(O)
    codes(O, A)
    B.go(a, [(B.read, O, [n], HOWS, True) for n in OLD])
    far = max(float(np.abs(np.load(O / f"parts/{n}.npz")[h] - np.load(A / f"stage415/parts/{'m' if n[0] == 'n' else n[0]}e{n.split('x')[1]}.npz")[h]).max()) for n in OLD for h in HOWS)
    (O / "gate.json").write_text(json.dumps({"R2, largest distance to stage 415 of a measure in a resample": far, "T, largest difference of a start": start, "passes": far <= KEEP}))
    if not far <= KEEP:
        raise SystemExit(f"R2 FAILS: stage 415's readings do not come out again: {far:.1e}")
    B.go(a, [(B.read, O, [n], HOWS, True) for n in NEW] + [(B.read, O, [n], HOWS) for n in CUT])
    print(f"ARMS {len(OLD) + len(NEW) + len(CUT)}, gate R2 {far:.1e}", flush=True)


def word1(gain, pairs, more):
    """Rule 1 of NOTES.md: gain of small matches from 256 to 1,024, its three copies, and that gain minus the one-match network's."""
    if gain[0] >= LINE and gain[1] > 0 and min(pairs) > 0 and more[1] > 0:
        return "MORE ROOM HELPS ONCE THE TASK ASKS FOR MORE"
    return "IT DOESN'T" if gain[2] < LINE else "CAN'T TELL"


def word2(lead):
    return "HELPS AT THIS SIZE" if lead[0] >= LINE and lead[1] > 0 else "not shown at this size"


def result(a):
    O, (names, w) = a.o, P.groups_of()
    if not json.loads((O / "gate.json").read_text())["passes"]:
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
    gaps |= {f"{WORDS[k]}, {d} minus {c}": side(f"{k}{d}") - side(f"{k}{c}") for k in "ns" for c, d in zip(SIZES, SIZES[1:])}
    gaps |= {f"{WORDS[k]}, 1,024 cut to 512 patterns, minus {label}": side(f"k{k}1024") - side(f"{k}{c}") for k in "ns" for c, label in ((1024, "uncut"), (512, "512 numbers"), (256, "256 numbers"))}
    gaps |= {f"{WORDS[k]}, {c}, minus the autoencoder with 512": side(f"{k}{c}") - side("q512") for k in "ns" for c in SIZES}
    out = {"gate": json.loads((O / "gate.json").read_text()), "gaps": {k: many(x) for k, x in gaps.items()}}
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
    np.savez(O / "draws.npz", groups=np.array(names), seeds=np.array(SEEDS), **arrays)
    (O / "result.json").write_text(json.dumps(out, indent=1))
    (O / "rule.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines) + "\nRESULT " + out["answer"], flush=True)


def bias(a):
    (a.o / "bias_run/bias").mkdir(parents=True, exist_ok=True)
    B.go(a, [(X.bias_one, a.o, n) for n in (*OLD, *NEW)])
    print("BIAS", len(OLD) + len(NEW), flush=True)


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
    O, g = a.o, Q.groups()
    names, w = list(g), np.stack(list(g.values()), axis=1)
    raw = {n: np.load(O / f"bias_run/bias/{n}_0_side.npz") for n in (*OLD, *NEW)}
    for n in raw:
        B.two_scans(O, raw[n], n)  # the bias is from both scans
    first = raw[f"s512x{SEEDS[0]}"]
    far = max(float(np.abs(raw[n][k] - np.load(a.adni / f"{st}/bias_run/bias/{b}_0_side.npz")[k]).max()) for n, (st, b) in MAPPED.items() for k in ("bias", "usual"))
    if not far <= Q.KEEP_BIAS or max(np.abs(x["price"] - first["price"]).max() for x in raw.values()) > 1e-9:
        raise SystemExit(f"B1 FAILS: the bias of the 512-number codes does not come out again ({far:.1e}), or the studies differ")
    kinds = [k for k in ARMS if not k.startswith("k")]
    arrays = {f"{k}_{key}": np.stack([raw[f"{k}x{s}"][key] @ w for s in SEEDS]) for k in kinds for key in ("bias", "usual")}
    if not all(np.isfinite(x).all() for x in arrays.values()):
        raise SystemExit("B2 FAILS: not finite")
    np.savez(O / "bias_draws.npz", groups=np.array(names), seeds=np.array(SEEDS), **arrays)
    at = names.index(MAIN)
    many = lambda x: {n: over(x[:, :, i]) for i, n in enumerate(names)} | {"pairs": x[:, 0, at].tolist()}
    out = {"gate B1, largest distance to stages 415 and 420": far, "nothing adjusted": float(first["price"][0] @ w[:, at]), "less bias": {}, "arms": {k: many(x) for k, x in arrays.items()}, "halved, of 245": {k: halved(raw, k) for k in kinds}}
    lines = [f"nothing adjusted {out['nothing adjusted']:.3f}; gate B1 {far:.1e}; above 0: the first leaves less"]
    for key, label in (("bias", "gentler adjustment"), ("usual", "usual adjustment")):
        pairs = [(f"n{c}", f"s{c}") for c in SIZES] + [(f"{k}1024", f"{k}256") for k in "ns"] + [(f"{k}{c}", "q512") for k in "ns" for c in SIZES]
        for one, two in pairs:
            v = out["less bias"][f"{label}; {one} against {two}"] = many(arrays[f"{two}_{key}"] - arrays[f"{one}_{key}"])
            lines.append(f"  {label}; {one} against {two}: {f3(v[MAIN])}; pairs " + " ".join(f"{y:+.4f}" for y in v["pairs"]))
        x = (arrays[f"n256_{key}"] - arrays[f"n1024_{key}"]) - (arrays[f"s256_{key}"] - arrays[f"s1024_{key}"])
        v = out["less bias"][f"{label}; what 1,024 instead of 256 saves, small matches minus one match"] = many(x)
        lines.append(f"  {label}; what 1,024 instead of 256 saves, small matches minus one match: {f3(v[MAIN])}")
    lines += [f"  {k}: {f3(v[MAIN])}" for k, v in out["arms"].items()] + [f"  halved of 245, {k}: {v['middle of the copies']} {v['each copy']}" for k, v in out["halved, of 245"].items()]
    read = json.loads((O / "result.json").read_text())["arms"]
    plot = [{"kind": WORDS[k.rstrip("0123456789")], "numbers a scan": size_of(k), "reading": read[f"{k}_side"][MAIN], "copies": read[f"{k}_side"]["copies"], "lesion load": read[f"{k}_side"].get("lesion load"),
             **({"bias left, gentler": out["arms"][f"{k}_bias"][MAIN], "bias left, usual": out["arms"][f"{k}_usual"][MAIN], "halved of 245": out["halved, of 245"][k]["middle of the copies"]} if k in kinds else {})} for k in ARMS]
    (O / "plot.json").write_text(json.dumps(plot, indent=1))
    (O / "bias.json").write_text(json.dumps(out, indent=1))
    (O / "bias.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines) + "\nBIAS RESULT", flush=True)


if __name__ == "__main__":
    import read428 as me  # so that workers load these functions by name

    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=("arms", "result", "bias", "biasresult"))
    p.add_argument("o", type=Path)
    p.add_argument("--adni", type=Path, required=True)
    p.add_argument("--jobs", type=int, default=8)
    a = p.parse_args()
    getattr(me, a.cmd)(a)
