"""Own parts read from saved codes: the tuned autoencoder, averaged codes, site and protocol averages out, 1 mm at the last step. Rules: RULES.md. Processor only, no training, group numbers only.
  python own418.py gate|read|result O --adni A [--jobs J]"""
import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np

SEEDS, HOWS, DRAWS, TWO, ONE = (42, 1, 2), ("side", "T1", "FLAIR"), 1000, "adni_n4_96_codebatch_predict0_c512_20k_j1p5_{}_scanonly_s{}_step20000.npz", "adni_n4_192_codebatch_predict0_c512_20k_j3_{}5_scanonly_s{}_step{}.npz"
# c: contrastive 2 mm; e: its matched autoencoder; a: the tuned autoencoder; x, p: contrastive and autoencoder at 1 mm. All at their last step
FILES = {"c": lambda s: f"stage333/exports/{TWO.format('aeenc', s)}", "e": lambda s: f"stage344/exports/{TWO.format('aerecon', s)}", "a": lambda s: f"stage353/exports/final_s{s}_40000.npz",
         "x": lambda s: f"stage276/exports/{ONE.format('aeenc', s, '20k')}", "p": lambda s: f"stage344/exports/{ONE.format('aerecon', s, '20000')}"}
SHA = {"c42": "8f8d0ba8fc6c", "c1": "f0a165c58f89", "c2": "e36dc258eb2e", "e42": "803cb3936fd1", "e1": "3fd67c278a25", "e2": "09a1c980dd15", "a42": "83002e4d6751", "a1": "216469a0f975", "a2": "7ffb52cc6255",
       "x42": "e8bf61fdcb94", "x1": "6f381b40e77e", "x2": "b732de19d0fd", "p42": "5cc6881228cb", "p1": "87b7ac442339", "p2": "a7bf4a680348"}
KNOWN = {("c", "faint"): .075, ("e", "faint"): .043, ("c", "all"): .112, ("e", "all"): .089}   # both scans, side by side
SAID, SAVED, LINE = .0006, 1e-4, .015


def codes(O, A, letters, ways):
    """Products between people for each code: as it is, both scans averaged (name starts with m: read as one scan), and less each site's (Y) or protocol's (P) average over the training people."""
    import aside418 as S
    import layers409 as L
    import levels_real418 as J
    import read384 as Q

    p, ids = Q.people_of(O, "all"), np.load(A / "stage384/ids.npy").astype(str)
    if "Y" in ways:
        group = S.info_of(A, ids)
        say = {k: {"groups with training people": len(set(v[:L.N]) - {None}), "people without": sum(g is None for g in v)} for k, v in group.items()}
        (O / "groups_used.json").write_text(json.dumps(say))
    for k in letters:
        for s in SEEDS:
            f = A / FILES[k](s)
            if hashlib.sha256(f.read_bytes()).hexdigest()[:12] != SHA[f"{k}{s}"]:
                raise SystemExit(f"A CHECK FAILS: another file for {k}{s}")
            code, who = Q.code_file(f)
            if not np.array_equal(np.concatenate(who), ids) or code.shape != (2, len(ids), 512):
                raise SystemExit(f"A CHECK FAILS: {k}{s} has other people or another width")
            made = {"": lambda: list(code), "m": lambda: [sum((v - v[:L.N].mean(0)) / (v[:L.N].std(0) + 1e-12) for v in code.astype(np.float64)) / 2] * 2,
                    "Y": lambda: [S.average_out(v, group["site"], L.N) for v in code], "P": lambda: [S.average_out(v, group[g], L.N) for v, g in zip(code, ("t1_protocol", "flair_protocol"))]}
            for w in ways:
                n = f"m{k}{s}" if w == "m" else f"{k}{s}{w}"
                if (w != "m" or k == "c") and not (O / f"local/gram_{n}.npz").exists():
                    J.save(O, n, made[w](), p)


def read_one(O, name, how):
    import levels_real418 as J

    J.SETS[name] = [name]
    J.read_one(O, name, how)


def reads(O, names, jobs):
    from joblib import Parallel, delayed

    Parallel(n_jobs=jobs)(delayed(read_one)(O, n, h) for n in names for h in (("side",) if n[0] == "m" else HOWS))


def measures():
    """The two rows' weights over the 253 measures: the faintest 64 alike; all 253 with the four families alike."""
    import all371 as X

    here = json.loads((Path(__file__).resolve().parent.parent / "stage418u/groups419.json").read_text())["groups"]["faint"]
    faint = np.isin(X.NAMES, here)
    if faint.sum() != 64:
        raise SystemExit("A CHECK FAILS: not 64 faint measures")
    return {"faint": faint / 64, "all": X.weights(X.COUNTS)}


def of(folder, name, how, w):
    """(1,001,) R2 of the own parts; row 0: the people as they are. one: the mean of the two scans alone."""
    if how == "one":
        return (of(folder, name, "T1", w) + of(folder, name, "FLAIR", w)) / 2
    r = np.load(folder / f"{name}_{how}.npy")
    if r.shape != (1 + DRAWS, 516) or not np.isfinite(r).all():
        raise SystemExit(f"A CHECK FAILS: {name} {how} is not whole")
    return (1 - r[:, 253:506]) @ w


def lead(x, y):
    """x, y (3 networks, 1,001) -> both means, lead and its 95% interval over people, with the networks drawn again."""
    d, rng = x - y, np.random.default_rng(0)
    b = d[rng.integers(0, 3, (DRAWS, 3)), np.arange(1, DRAWS + 1)[:, None]].mean(1)
    return {"first": float(x[:, 0].mean()), "second": float(y[:, 0].mean()), "lead": float(d[:, 0].mean()), "interval": [float(v) for v in np.percentile(b, [2.5, 97.5])], "each network": d[:, 0].tolist()}


def word(r):
    low, high = r["interval"]
    return "LEADS" if r["lead"] >= LINE and low > 0 else "ABOUT THE SAME" if low > -LINE and high < LINE else "CAN'T TELL"


def gate(a):
    """The matched pair read again from its codes, before any other code is opened."""
    O, A = a.o, a.adni
    for f in ("local", "reads"):
        (O / f).mkdir(parents=True, exist_ok=True)
    for f in ("people.npz", "own.npz"):
        if not (O / "local" / f).exists():
            (O / "local" / f).symlink_to((A / "stage418five/local" / f).resolve())
    codes(O, A, "ce", ("",))
    reads(O, [f"{k}{s}" for k in "ce" for s in SEEDS], a.jobs)
    w, got, far = measures(), {}, 0.0
    for (k, row), known in KNOWN.items():
        got[f"{k} {row}"] = v = float(np.mean([of(O / "reads", f"{k}{s}", "side", w[row])[0] for s in SEEDS]))
        far = max(far, abs(v - known))
    saved = max(float(np.abs(of(O / "reads", f"{k}{s}", h, w[r]) - of(A / "stage418five/reads", f"{k}{s}", h, w[r])).max()) for k in "ce" for s in SEEDS for h in HOWS for r in w)
    text = json.dumps({"read again": got, "largest gap to the known numbers": far, "largest gap to the saved rows": saved})
    if not (far <= SAID and saved <= SAVED):
        raise SystemExit(f"A CHECK FAILS: the matched pair does not come back: {text}")
    (O / "gate.json").write_text(text)
    print("GATE PASSES", text, flush=True)


def read(a):
    O, A = a.o, a.adni
    if not (O / "gate.json").exists():
        raise SystemExit("the gate has not passed")
    codes(O, A, "a", ("",))
    codes(O, A, "c", ("m",))
    codes(O, A, "cea", ("Y", "P"))
    codes(O, A, "xp", ("",))
    reads(O, [*(f"a{s}" for s in SEEDS), *(f"mc{s}" for s in SEEDS), *(f"{k}{s}{w}" for w in "YP" for k in "cea" for s in SEEDS), *(f"{k}{s}" for k in "xp" for s in SEEDS)], a.jobs)
    print("READ DONE", flush=True)


ROWS = [("(a) contrastive - tuned autoencoder", "c{}", "a{}"), ("(b) contrastive averaged - tuned autoencoder side by side", "mc{}", "a{}"),
        ("(c) matched pair, as it is", "c{}", "e{}"), ("(c) matched pair, site averages out", "c{}Y", "e{}Y"), ("(c) matched pair, protocol averages out", "c{}P", "e{}P"),
        ("(c) tuned pair, site averages out", "c{}Y", "a{}Y"), ("(c) tuned pair, protocol averages out", "c{}P", "a{}P"), ("(d) 1 mm, last step", "x{}", "p{}"), ("(other) tuned - matched autoencoder", "a{}", "e{}")]


def result(a):
    O, w = a.o, measures()
    out, lines = {"gate": json.loads((O / "gate.json").read_text()), "groups": json.loads((O / "groups_used.json").read_text()), "rows": {}}, []
    for title, x, y in ROWS:
        for h, scans in (("side", "both scans"), ("one", "one scan")):
            if x[0] == "m" and h == "one":
                continue
            for r in w:
                v = [np.stack([of(O / "reads", n.format(s), h, w[r]) for s in SEEDS]) for n in (x, y)]
                q = out["rows"][f"{title} | {scans} | {r}"] = lead(*v)
                lines.append(f"{title} | {scans} | {'faintest 64' if r == 'faint' else 'all 253'} | {q['first']:.3f} | {q['second']:.3f} | {q['lead']:+.3f} [{q['interval'][0]:+.3f}, {q['interval'][1]:+.3f}] | {' '.join(f'{d:+.3f}' for d in q['each network'])}")
    out["rule"] = word(out["rows"]["(a) contrastive - tuned autoencoder | both scans | faint"])
    head = [f"RULE, faintest 64, both scans, side by side, contrastive against the tuned autoencoder: {out['rule']}", f"gate: {json.dumps(out['gate'])}", f"groups: {json.dumps(out['groups'])}", "", "comparison | scans | measures | first | second | lead [95%] | each network"]
    (O / "result.json").write_text(json.dumps(out, indent=1))
    (O / "result.txt").write_text("\n".join(head + lines) + "\n")
    print("\n".join(head + lines) + "\nRESULT DONE", flush=True)


if __name__ == "__main__":
    import own418   # so that workers load these functions by name

    q = argparse.ArgumentParser()
    q.add_argument("what", choices=("gate", "read", "result"))
    q.add_argument("o", type=Path)
    q.add_argument("--adni", type=Path, required=True)
    q.add_argument("--jobs", type=int, default=14)
    b = q.parse_args()
    getattr(own418, b.what)(b)
