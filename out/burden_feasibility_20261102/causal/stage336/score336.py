"""Stage 336's scorer (rules in causal/stage336/NOTES.md, written 24 Dec 2026 before this code or any result): the scan swap on the
saved 1 mm codes. The loader, the table of measures and the reader are stages 313, 304 and 281's, unchanged. Nothing is trained.

  python score336.py read OUT.npz --kind R1|P1|P1t|R256|...|image --adni DIR --bank2 DIR --anchors CSV --freesurfer CSV --manifest CSV   # cluster
  python score336.py join SCORE.json --parts DIR --adni DIR                                                                              # cluster
  python score336.py rules SCORE.json [--txt TXT]                                                                                        # PC

Only group results are written: no subject ID, no per-person value.
"""
import argparse
import json
import re
import time
from pathlib import Path

import numpy as np

import swap336 as W

PAIR = {512: ("R1", "P1", "P1t"), **{w: (f"R{w}", f"P{w}", f"P{w}t") for w in (256, 128, 64)}}
GATED = PAIR[512]  # these must repeat stage 313's one-scan reads
KINDS = (*(k for w in PAIR for k in PAIR[w]), "image")
TOL = .002
ID_PATTERN = re.compile(r"[0-9]{3}_S_[0-9]{3,5}")
FIT_PEOPLE = (710, 272)


def cross(codes, y, folds, predict):
    """Every person predicted by a reader and a mapping fitted on the other folds. codes: (2, people, units)."""
    out = {}
    for held in folds:
        fit = np.setdiff1d(np.arange(len(y)), held)
        for way, p in W.one_run(codes[:, fit], codes[:, held], y[fit], predict).items():
            out.setdefault(way, np.zeros((2, *y.shape)))[:, held] = p
    return out


def read_cmd(a):
    import adni_anchors as A
    import both304 as B
    import code_to_code as T
    import core281 as C
    import score315  # noqa: F401  (gives stage 313's loader the narrower autoencoders)
    import score313 as Z

    Z.UNITS = {**Z.UNITS, "P1t": 512}  # stage 315's list left it out
    t0 = time.time()
    if a.kind == "image":
        _, ids = Z.load(a.adni, ["R1"])
        s = A.image_scores(a.bank2)
        assert np.array_equal(ids[0], s["ids_train"]) and np.array_equal(ids[1], np.concatenate([s["ids_val"], s["ids_test"]]))
        codes = {0: (s["train"].astype(np.float64), np.concatenate([s["val"], s["test"]], axis=1).astype(np.float64))}
    else:
        codes, ids = Z.load(a.adni, [a.kind])
        codes = codes[a.kind]
    names, rows, y, cov, seed = B.table("whole", ids, a)
    assert cov is None
    held = rows >= len(ids[0])
    n_fit, n_new = int((~held).sum()), int(held.sum())
    assert not held[:n_fit].any() and (n_fit, n_new) == FIT_PEOPLE, (n_fit, n_new)
    predict, idx, out = C.predict_k("wide"), A.boot_indices(n_new, seed=seed), {}
    for s, (tr, new) in codes.items():
        x = np.concatenate([tr, new], axis=1)[:, rows]
        parts = {"main": W.one_run(x[:, :n_fit], x[:, n_fit:], y[:n_fit], predict, extras=True),
                 "newonly": cross(x[:, n_fit:], y[n_fit:], T.fold_list(n_new), predict)}
        if a.kind in GATED:
            whole = np.stack([C.cross_predict(x[v], y, T.fold_list(len(rows)), predict)[1]["kernel"][held] for v in range(2)])
            parts["all982"] = {"same": whole}
        for part, pred in parts.items():
            for way, (r2, boot) in W.scores(pred, y[n_fit:], idx).items():
                out[f"r2|{part}|{way}|{s}"], out[f"boot|{part}|{way}|{s}"] = r2, boot.astype(np.float32)
        print(f"{a.kind} run {s}: {time.time() - t0:.0f} s", flush=True)
    np.savez(a.out, kind=a.kind, names=np.array(names, dtype=str), people=np.array([n_fit, n_new]), **out)
    print(f"READ {a.kind}: {len(names)} measures, fitted on {n_fit}, scored on {n_new}", flush=True)


def join_cmd(a):
    parts, adni = Path(a.parts), Path(a.adni)
    ref = json.loads((adni / "stage281/score.json").read_text())["freesurfer"]["whole"]["features"]
    readable = {f["name"]: f["image_readable_old"] for f in ref}
    names, cell, miss = None, {}, {}
    for kind in KINDS:
        if kind == "image" and not (parts / "read_image.npz").exists():
            print("NO IMAGE PART: the described image comparison is missing", flush=True)
            continue
        with np.load(parts / f"read_{kind}.npz", allow_pickle=False) as d:
            these = [str(x) for x in d["names"]]
            assert names is None or names == these
            names = these
            keep = np.array([bool(readable[x]) for x in names])
            for key in d.files:
                if key.startswith("r2|"):
                    _, part, way, s = key.split("|")
                    r2, boot = d[key], d["boot" + key[2:]].astype(np.float64)
                    cell.setdefault((kind, part), {}).setdefault(int(s), {})[way] = W.means(r2, boot, keep)
                    cell.setdefault((kind, part, "each"), {}).setdefault(int(s), {})[way] = [float(q) for q in r2[:, keep].mean(1)]
            if kind in GATED:
                for v, view in enumerate(W.VIEWS):
                    with np.load(adni / f"stage313/score/parts/read_{kind}_{view}.npz", allow_pickle=False) as old:
                        assert [str(x) for x in old["names"]] == names
                        miss[f"{kind} {view}"] = max(float(np.abs(d[f"r2|all982|same|{s}"][v] - old["r2"][i]).max()) for i, s in enumerate(W.SEEDS))
    out = {"measures": int(keep.sum()), "gate": miss, "gaps": {}, "levels": {}}
    for (kind, part, *each), runs in cell.items():
        if each:
            out["levels"].setdefault(f"{kind} {part}", {})["by reader's scan type"] = {way: [float(q) for q in np.median([r[way] for r in runs.values()], 0)] for way in runs[next(iter(runs))]}
        else:
            out["levels"].setdefault(f"{kind} {part}", {}).update({way: {"point": float(np.median([r[way][0] for r in runs.values()])),
                "interval": W.interval(np.median([r[way][1] for r in runs.values()], 0)), "runs": {str(s): r[way][0] for s, r in runs.items()}} for way in runs[next(iter(runs))]})
    for w, (c, own, twin) in PAIR.items():
        for tag, other in (("partner's step", twin), ("own stop", own)):
            for part in ("main", "newonly"):
                g = W.gaps(cell[c, part], cell[other, part])
                out["gaps"][f"{w} | {tag} | {part}"] = {**g, "loss counts for": W.counts(g["loss"]), "swapped counts for": W.counts(g["swapped"]), "words": W.verdict(g)}
            for way in ("nomap", *(f"few{n}" for n in W.FEW)):
                view = lambda k: {s: {"same": r["same"], "swap": r[way]} for s, r in cell[k, "main"].items()}
                out["gaps"][f"{w} | {tag} | {way}"] = W.gaps(view(c), view(other))
    text = json.dumps(out, indent=1)
    if ID_PATTERN.search(text):
        raise SystemExit("REFUSED: the result holds a subject ID")
    tmp = Path(str(a.out) + ".part")
    tmp.write_text(text)
    tmp.replace(a.out)
    print("JOINED", {k: round(v, 6) for k, v in miss.items()}, flush=True)


def rules(a):
    d = json.loads(Path(a.out).read_text())
    f = lambda x: f"{x:+.3f}"
    show = lambda g: f"{f(g['point'])} [{f(g['interval'][0])}, {f(g['interval'][1])}]"
    worst = max(d["gate"].values())
    ok = len(d["gate"]) == 6 and worst <= TOL and d["measures"] == 192
    lines = [f"GATE, stage 315's one-scan scores repeat within {TOL}: largest miss of any measure, run and scan type {worst:.6f}; {d['measures']} measures: {'PASS' if ok else 'FAIL, nothing is read'}"]
    if ok:
        g = d["gaps"]["512 | partner's step | main"]
        lines += ["", f"RESULT: {g['words']}",
                  f"  Loss gap (the real test): {show(g['loss'])}; pairs of runs {f(min(g['loss']['pairs']))} to {f(max(g['loss']['pairs']))}; counts for: {g['loss counts for']}",
                  f"    drop on the swap: contrastive {f(g['loss']['contrastive'])}, autoencoder {f(g['loss']['autoencoder'])}",
                  f"  Swapped score gap: {show(g['swapped'])}; pairs {f(min(g['swapped']['pairs']))} to {f(max(g['swapped']['pairs']))}; counts for: {g['swapped counts for']}", "",
                  "DESCRIBED, no rule. Scores (R2, mean of the measures; the middle run): same scan type | swapped with mapping | no mapping | mapping learned from 25, 50, 100, 200 people"]
        for kind in (k for k in KINDS if f"{k} main" in d["levels"]):
            q = d["levels"][f"{kind} main"]
            lines.append(f"  {kind:6s} " + " | ".join(f"{q[w]['point']:.3f}" for w in ("same", "swap", "nomap")) + " | " + ", ".join(f"{q[f'few{n}']['point']:.3f}" for n in W.FEW)
                         + "; by the reader's scan type T1, FLAIR: same " + ", ".join(f"{x:.3f}" for x in q["by reader's scan type"]["same"]) + "; swapped " + ", ".join(f"{x:.3f}" for x in q["by reader's scan type"]["swap"]))
        lines.append("Fitted only on new people: same | swapped")
        for kind in (k for k in KINDS if f"{k} main" in d["levels"]):
            q = d["levels"][f"{kind} newonly"]
            lines.append(f"  {kind:6s} {q['same']['point']:.3f} | {q['swap']['point']:.3f}")
        lines.append("Gaps, contrastive ahead is positive: loss gap; swapped score gap")
        for key, g in d["gaps"].items():
            lines.append(f"  {key}: {show(g['loss'])}; {show(g['swapped'])}" + (f"  ({g['words']})" if "words" in g else ""))
    text = "\n".join(lines) + "\n"
    if a.txt:
        Path(a.txt).write_text(text)
    print(text, end="")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=("read", "join", "rules"))
    p.add_argument("out")
    p.add_argument("--kind", choices=KINDS)
    for flag in ("--adni", "--bank", "--bank2", "--anchors", "--freesurfer", "--manifest", "--parts", "--txt"):
        p.add_argument(flag)
    a = p.parse_args()
    {"read": read_cmd, "join": join_cmd, "rules": rules}[a.cmd](a)


if __name__ == "__main__":
    main()
