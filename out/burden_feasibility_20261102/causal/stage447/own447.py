"""Stage 447 (rules: NOTES.md, frozen before any own part of a network with small matches was read): own parts of the networks with small matches, from saved codes. Processor only, no training, group numbers only.
The reader, people, measures, resamples and intervals are stage 418's own418.py, imported as it stands; only the code files are new.
  python own447.py gate|read|check|result O --adni A --which now|late [--jobs J]
     gate    the matched 2 mm pair again (own418's gate), before any other code is opened
     read    the other codes; prints no number
     check   own parts known before, and every code's plain R2 as its own stage's scoring has it; prints no new number
     result  the words, the table, the differences"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

import own418 as W

SEEDS, HOWS, LINE = W.SEEDS, W.HOWS, W.LINE
TWO, ONE = "adni_n4_96_codebatch_predict0_{}_20k_j1p5_{}_scanonly_s{}_step20000.npz", "adni_n4_192_codebatch_predict0_{}_c512_20k_j3_{}_scanonly_s{}_step20000.npz"
# letter: what, numbers a scan, file. No letter may be m: read384 reads such a set as one scan
KINDS = {"c": ("2 mm, contrastive, one match (333)", 512, W.FILES["c"]), "e": ("2 mm, plain autoencoder (344)", 512, W.FILES["e"]),
         "t": ("2 mm, tuned contrastive (404)", 512, lambda s: f"stage404/exports/final_s{s}_20000.npz"), "a": ("2 mm, tuned autoencoder (353)", 512, W.FILES["a"]),
         "n": ("2 mm, contrastive, small matches T1-FLAIR (415)", 512, lambda s: "stage415/exports/" + TWO.format("small256w4_c512", "aeenc", s)),
         "o": ("2 mm, contrastive, small matches within a scan (420)", 512, lambda s: "stage420/exports/" + TWO.format("own256w4_c512", "aeenc", s)),
         "b": ("2 mm, autoencoder, small matches within a scan (420)", 512, lambda s: "stage420/exports/" + TWO.format("own256share_c512", "aerecon", s)),
         "f": ("2 mm, contrastive, small matches in 64 boxes (430)", 512, lambda s: "stage430/exports/" + TWO.format("small64w4_c512", "aeenc", s)),
         "w": ("2 mm, contrastive, small matches, 1,024 numbers (428)", 1024, lambda s: "stage428/exports/" + TWO.format("small256w4_c1024", "aeenc", s)),
         "x": ("1 mm, contrastive, one match (276)", 512, W.FILES["x"]), "p": ("1 mm, plain autoencoder (344)", 512, W.FILES["p"]),
         "y": ("1 mm, contrastive, small matches T1-FLAIR (421)", 512, lambda s: "stage421/exports/" + ONE.format("small256w4", "aeenc5", s)),
         "z": ("1 mm, autoencoder, small matches within a scan (427)", 512, lambda s: "stage427/exports/" + ONE.format("own256share", "aerecon5", s))}
SHA = {k: v for k, v in W.SHA.items()} | {
    "t42": "27af9ec65fd5", "t1": "947c06e97992", "t2": "91df82ddcfa4", "n42": "bf05f410c945", "n1": "4e1440a65ce2", "n2": "68434f85f7c0", "o42": "68917113942e", "o1": "87f0fb8bf02d", "o2": "1af4fd1f3766",
    "b42": "019bbdb3e3d4", "b1": "59127576dec5", "b2": "8b55b1864066", "f42": "13d88d025234", "f1": "88df0a1b28ca", "f2": "ecd93019ddd5", "w42": "b83eb2ee32a3", "w1": "fd69051d9487", "w2": "41e4dd33ed83",
    "y42": "3857422598ff", "y1": "ebeaf38d3ce8", "y2": "41b5624b9ef7"}  # z has none: stage 427 was still training; its files are held to their name, step and stage 427's own plain R2
WHICH = {"now": "cetanobfwxpy", "late": "cexpyz"}
NEAR = .0005
SHOWN = {"white-matter lesions": ("ST128SV",), "hippocampus": ("ST29SV", "ST88SV"), "third ventricle": ("ST127SV",), "fourth ventricle": ("ST9SV",), "inferior lateral ventricles": ("ST30SV", "ST89SV")}
RULES = {"now": [("RULE 1, contrastive with small matches T1-FLAIR minus the autoencoder with small matches", "n", "b", "lead"), ("RULE 2, contrastive with small matches within a scan minus the same autoencoder", "o", "b", "lead"),
                 ("RULE 3, what small matches bring the contrastive network", "n", "c", "gain"), ("RULE 3, what small matches bring the autoencoder", "b", "e", "gain")],
         "late": [("RULE 4, 1 mm: contrastive with small matches T1-FLAIR minus the autoencoder with small matches", "y", "z", "lead")]}
BESIDE = {"now": [("n", "a"), ("n", "t"), ("t", "a"), ("o", "c"), ("n", "o"), ("y", "x"), ("y", "p"), ("x", "p"), ("f", "n"), ("w", "n")], "late": [("z", "p"), ("z", "x"), ("y", "x"), ("y", "p")]}


def word(r):
    """The words of NOTES.md: LEADS asks for the size, the interval and all three networks."""
    low, high = r["interval"]
    if r["lead"] >= LINE and low > 0 and min(r["each network"]) > 0:
        return "LEADS"
    return "ABOUT THE SAME" if low > -LINE and high < LINE else "CAN'T TELL"


def codes(O, A, letters):
    import levels_real418 as J
    import read384 as Q

    p, ids = Q.people_of(O, "all"), np.load(A / "stage384/ids.npy").astype(str)
    for k in letters:
        _, width, file = KINDS[k]
        for s in SEEDS:
            f, n = A / file(s), f"{k}{s}"
            if n in SHA and hashlib.sha256(f.read_bytes()).hexdigest()[:12] != SHA[n]:
                raise SystemExit(f"A CHECK FAILS: another file for {n}")
            code, who = Q.code_file(f)
            if not np.array_equal(np.concatenate(who), ids) or code.shape != (2, len(ids), width) or not np.isfinite(code).all():
                raise SystemExit(f"A CHECK FAILS: {n} has other people, another width or a missing number")
            if n not in SHA:
                meta = json.loads(str(np.load(f)["meta"]))
                if meta["step"] != 20000 or not meta["run"].startswith(f.name[:-4]):
                    raise SystemExit(f"A CHECK FAILS: {n} is not the expected network")
            if not (O / f"local/gram_{n}.npz").exists():
                J.save(O, n, list(code), p)


def gate(a):
    a.o.mkdir(parents=True, exist_ok=True)
    W.gate(a)


def read(a):
    if not (a.o / "gate.json").exists():
        raise SystemExit("the gate has not passed")
    rest = [k for k in WHICH[a.which] if k not in "ce"]
    codes(a.o, a.adni, rest)
    W.reads(a.o, [f"{k}{s}" for k in rest for s in SEEDS], a.jobs)
    print("READ DONE", len(rest) * 3, flush=True)


def plain(O, name, how, w):
    r = np.load(O / "reads" / f"{name}_{how}.npy")
    return float((1 - r[0, :253]) @ w)


def check(a):
    """Second gate. Known numbers: known447.json, taken from the earlier stages' group results; the plain R2 of stage 427's codes from its own result."""
    O, w = a.o, W.measures()
    known = json.loads((Path(__file__).resolve().parent / "known447.json").read_text())
    if "z" in WHICH[a.which]:
        arms = json.loads((a.adni / "stage427/result.json").read_text())["arms"]
        known["plain"]["z"] = {h: arms[f"b_{h}"]["copies"] for h in HOWS}
    letters, far = WHICH[a.which], {}
    if any(k not in known["plain"] for k in letters):
        raise SystemExit("A CHECK FAILS: a code has no known plain R2")
    far["plain R2"] = max((abs(plain(O, f"{k}{s}", h, w["all"]) - known["plain"][k][h][i]), f"{k}{s} {h}") for k in letters for h in HOWS for i, s in enumerate(SEEDS))
    far["own parts known before"] = max((abs(float(np.mean([W.of(O / "reads", f"{k}{s}", h, w[r])[0] for s in SEEDS])) - v), f"{k} {h} {r}") for k, x in known["own"].items() if k in letters for h, y in x.items() for r, v in y.items())
    counted = {"codes": len(letters) * 3, "own parts": sorted(k for k in known["own"] if k in letters)}
    text = json.dumps({**{k: [float(f"{v[0]:.3g}"), v[1]] for k, v in far.items()}, **counted})
    if not all(v[0] <= NEAR for v in far.values()):
        raise SystemExit(f"A CHECK FAILS: known numbers do not come back: {text}")
    (O / "check.json").write_text(text)
    print("CHECK PASSES", text, flush=True)


def result(a):
    import all371 as X

    O, w, letters = a.o, W.measures(), WHICH[a.which]
    if not (O / "check.json").exists():
        raise SystemExit("the second gate has not passed")
    title = {"faint": "faintest 64", "all": "all 253"}
    ways, scans = ("side", "T1", "FLAIR", "one"), {"side": "both scans", "T1": "T1 alone", "FLAIR": "FLAIR alone", "one": "mean of the two scans alone"}
    draws = {f"{k}|{h}|{r}": np.stack([W.of(O / "reads", f"{k}{s}", h, w[r]) for s in SEEDS]) for k in letters for h in ways for r in w}
    draws |= {f"{k}|{h}|{n}": np.stack([W.of(O / "reads", f"{k}{s}", h, np.isin(X.NAMES, m) / len(m)) for s in SEEDS]) for k in letters for h in ("side",) for n, m in SHOWN.items()}
    out = {"gate": json.loads((O / "gate.json").read_text()), "check": json.loads((O / "check.json").read_text()), "rules": {}, "beside": {}, "codes": {}}
    say = lambda q: f"{q['first']:.4f} | {q['second']:.4f} | {q['lead']:+.4f} [{q['interval'][0]:+.4f}, {q['interval'][1]:+.4f}] | " + " ".join(f"{d:+.4f}" for d in q["each network"])
    lines = [f"stage 447, {a.which}; first gate {json.dumps(out['gate'])}", f"second gate {json.dumps(out['check'])}", ""]
    for name, x, y, kind in RULES[a.which]:
        for r in ("faint", "all"):
            q = W.lead(draws[f"{x}|side|{r}"], draws[f"{y}|side|{r}"])
            q["word"] = word(q) if kind == "lead" else "YES" if word(q) == "LEADS" else "NOT SHOWN"
            out["rules"][f"{name} | {r}"] = q
            lines.append(f"{name}; {title[r]}: {q['word']} | {say(q)}")
    lines += ["", "own parts, mean of three networks (42, 1, 2) | " + " | ".join(f"{scans[h]}, {title[r]}" for h in ways for r in w)]
    for k in letters:
        c = out["codes"][KINDS[k][0]] = {f"{h}|{r}": draws[f"{k}|{h}|{r}"][:, 0].tolist() for h in ways for r in w}
        lines.append(f"{KINDS[k][0]} | " + " | ".join(f"{np.mean(v):.4f} ({', '.join(f'{z:.3f}' for z in v)})" for v in c.values()))
    lines += ["", "differences, described only: comparison | scans | measures | first | second | difference [95%] | each network"]
    for x, y in [(x, y) for _, x, y, _ in RULES[a.which]] + BESIDE[a.which]:
        for h in ways:
            for r in w:
                q = out["beside"][f"{x} - {y} | {h} | {r}"] = W.lead(draws[f"{x}|{h}|{r}"], draws[f"{y}|{h}|{r}"])
                lines.append(f"{KINDS[x][0]} - {KINDS[y][0]} | {scans[h]} | {title[r]} | {say(q)}")
    lines += ["", "own part of single measures, both scans, mean of three networks | " + " | ".join(SHOWN)]
    for k in letters:
        v = out["codes"][KINDS[k][0]]["single"] = {n: float(draws[f"{k}|side|{n}"][:, 0].mean()) for n in SHOWN}
        lines.append(f"{KINDS[k][0]} | " + " | ".join(f"{z:.3f}" for z in v.values()))
    for x, y in [(x, y) for _, x, y, _ in RULES[a.which]]:
        for n in SHOWN:
            q = out["beside"][f"{x} - {y} | side | {n}"] = W.lead(draws[f"{x}|side|{n}"], draws[f"{y}|side|{n}"])
            lines.append(f"{KINDS[x][0]} - {KINDS[y][0]} | both scans | {n} | {say(q)}")
    np.savez(O / "draws.npz", **draws)  # rows: networks; columns: the people as they are, then 1,000 resamples; group numbers
    (O / "result.json").write_text(json.dumps(out, indent=1))
    (O / "result.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines) + "\nRESULT DONE", flush=True)


if __name__ == "__main__":
    q = argparse.ArgumentParser()
    q.add_argument("what", choices=("gate", "read", "check", "result"))
    q.add_argument("o", type=Path)
    q.add_argument("--adni", type=Path, required=True)
    q.add_argument("--which", choices=tuple(WHICH), required=True)
    q.add_argument("--jobs", type=int, default=14)
    b = q.parse_args()
    globals()[b.what](b)
