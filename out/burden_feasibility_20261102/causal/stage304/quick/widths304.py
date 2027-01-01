"""Stage 304, quick check W (rule in causal/stage304/NOTES.md, written before this code or any result): quick check Q's
comparison on stage 288's codes trained at 256 and 128 units. both304.py's tables, reader, resamples and words, unchanged.
Nothing is trained. Group results only: no subject ID, no per-person value.

  python widths304.py read PART.npz --width 256|128 --table T --how H --code R|A <stage 281's input flags>      # cluster
  python widths304.py gate PART.json --width 256|128 --table whole|own --code R|A --ref281 F <the same flags>    # cluster
  python widths304.py join OUT.json --parts DIR --parts512 DIR --ref281 F --ref288 F                             # cluster
  python widths304.py rule OUT.json [--out TXT]
"""

import argparse
import json
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

import both304 as B
import core281 as C
import score281 as S

STEPS = {256: {42: 6000, 1: 8000, 2: 8000}, 128: {42: 12000, 1: 18000, 2: 12000}}  # stage 288's stopping points
RUN = "adni_n4_96_codebatch_predict0_c{w}_20k_j3_aeenc_scanonly_s{s}_step{k}k.npz"
FAMILY = {"R": "C", "A": "A"}  # stage 288's letters for the two models


def code_paths(root, w):
    """both304's six labels (its names say 512; here they stand for the same model and seed at width w) -> files."""
    root = Path(root) / "stage288"
    out = {f"Rstop_s{s}": root / "exports_ckpt" / RUN.format(w=w, s=s, k=k // 1000) for s, k in STEPS[w].items()}
    out.update({f"ae512_s{s}": root / "ae" / f"ae96_u{w}_s{s}" / "trained.npz" for s in STEPS[w]})
    return out


def load(a):
    import adni_anchors as A

    codes = code_paths(a.adni, a.width)
    assert S.export_steps(codes) == {f"Rstop_s{s}": k for s, k in STEPS[a.width].items()}, "not stage 288's stopping steps"
    reps, ids = A.representations({k: str(p) for k, p in codes.items()}, {}, [], None)
    assert set(reps) == set(B.LABELS) - {S.IMAGE} and all(int(r[1]) == a.width for r in reps.values()), "wrong width"
    return reps, ids


def readable_of(ref281, table, names):
    old = {f["name"]: f["image_readable_old"] for f in json.loads(Path(ref281).read_text())["freesurfer"][table]["features"]}
    return np.array([old[x] for x in names])


def read_cmd(a):
    t0 = time.time()
    reps, ids = load(a)
    names, rows, y, cov, seed = B.table(a.table, ids, a)
    r2, boot, held = B.read(reps, rows, len(ids[0]), y, cov, seed, a.how, B.CODES[a.code])
    np.savez(a.out, width=a.width, table=a.table, how=a.how, code=a.code, names=names, r2=r2, boot=boot, held=held, n=len(rows))
    print(f"READ {a.width} {a.table} {a.how} {a.code}: {len(names)} measures, {held} held out, {time.time() - t0:.0f} s", flush=True)


def gate_cmd(a):
    """Stage 288's own one-scan mean (its reader settings: core281's old grid), recomputed from the same files."""
    import score260

    reps, ids = load(a)
    names, rows, y, _, seed = B.table(a.table, ids, a)
    score260.RECORD.clear()  # its tally of settings is per grid; stage 281 clears it before each grid too
    res = C.read_group(reps, rows, len(ids[0]), y, C.predict_k("old"), labels=B.CODES[a.code], boot_seed=seed)
    m = S.m_of(res, B.CODES[a.code], readable_of(a.ref281, a.table, names))
    Path(a.out).write_text(json.dumps({"width": a.width, "table": a.table, "code": a.code, "M": m}))
    print(f"GATE {a.width} {a.table} {a.code}: M {m:.6f}", flush=True)


def load_parts(folder, w, t, folder512):
    """One table's parts at width w in both304's layout. The image's reads do not depend on the width: quick check Q's."""
    parts = {}
    for h in B.HOW:
        got = {}
        for c in B.CODES:
            p = Path(folder512) / f"{t}_{h}_{c}.npz" if w == 512 or c == "image" else Path(folder) / f"w{w}_{t}_{h}_{c}.npz"
            with np.load(p) as d:
                got[c] = {k: d[k] for k in ("names", "r2", "boot", "held", "n")}
        for c in got:
            assert all(np.array_equal(got[c][k], got["R"][k]) for k in ("names", "held", "n")), (w, t, h, c)
        parts[h] = SimpleNamespace(names=[str(x) for x in got["R"]["names"]], held=int(got["R"]["held"]), n=int(got["R"]["n"]),
                                   **{k: np.concatenate([got[c][k] for c in B.CODES]) for k in ("r2", "boot")})
    return parts


def middle(parts, h, c):
    """The seeds' median: per measure, and per resample and measure."""
    return np.median(B.pick(parts[h].r2, c), 0), np.median(B.pick(parts[h].boot, c).astype(np.float64), 0)


def contrast(p, b, k):
    """A difference averaged over the measures in k, with its 95% interval."""
    d = b[:, k].mean(1)
    return [float(p[k].mean()), float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))]


def extras(parts, ref, k):
    """Described: each model at its best of the three ways; one scan's contrastive code against the autoencoder's two;
    this width against 512 units (each model, both scans) and how the lead changes from 512."""
    m = {(h, c): middle(parts, h, c) for h in B.HOW for c in ("R", "A")}
    m5 = {c: middle(ref, "both", c) for c in ("R", "A")}
    best = {c: [np.maximum.reduce([m[h, c][i] for h in B.HOW]) for i in (0, 1)] for c in ("R", "A")}
    one = [np.median((B.pick(getattr(parts["T1"], x), "R").astype(np.float64) + B.pick(getattr(parts["FLAIR"], x), "R")) / 2, 0)
           for x in ("r2", "boot")]
    sub = lambda x, y: contrast(x[0] - y[0], x[1] - y[1], k)
    lead = lambda q: [q["R"][i] - q["A"][i] for i in (0, 1)]
    return {"best": sub(best["R"], best["A"]), "best_R": float(best["R"][0][k].mean()), "best_A": float(best["A"][0][k].mean()),
            "one_R_minus_both_A": sub(one, m["both", "A"]), "R_minus_512": sub(m["both", "R"], m5["R"]),
            "A_minus_512": sub(m["both", "A"], m5["A"]), "lead_minus_512": sub(lead({c: m["both", c] for c in "RA"}), lead(m5))}


def join(a):
    out, ref288 = {"gate": []}, json.loads(Path(a.ref288).read_text())["anatomy"]
    for w in STEPS:
        for t in ("whole", "own"):
            for c in ("R", "A"):
                g = json.loads((Path(a.parts) / f"gate_w{w}_{t}_{c}.json").read_text())
                want = ref288[t]["M"][f"{FAMILY[c]}{w}"]["heldout"]["point"]
                out["gate"].append({**g, "stage288": want, "miss": abs(g["M"] - want)})
    for w in (512, *STEPS):
        out[str(w)] = {}
        for t in B.TABLES:
            parts, ref = load_parts(a.parts, w, t, a.parts512), load_parts(a.parts, 512, t, a.parts512)
            names = parts["both"].names
            assert names == ref["both"].names
            readable = None if t == "wmh" else readable_of(a.ref281, t, names)
            r = {"names": names, "n": parts["both"].n, "held": parts["both"].held, **B.summary(parts, readable)}
            r["extra"] = {"mean": extras(parts, ref, np.ones(len(names), bool) if readable is None else readable)}
            if B.LESION in names:
                r["extra"][B.LESION] = extras(parts, ref, np.array([x == B.LESION for x in names]))
            out[str(w)][t] = r
    Path(a.out).write_text(json.dumps(out))
    print("JOINED; largest gate miss", max(g["miss"] for g in out["gate"]), flush=True)


def rule(path, out=None):
    d = json.loads(Path(path).read_text())
    miss = max(g["miss"] for g in d["gate"])
    lines = [f"Gate: largest miss against stage 288's one-scan means {miss:.6f}: {'PASS' if miss <= B.TOL else 'FAIL, nothing is read'}"]
    if miss <= B.TOL:
        iv = lambda x: f"{x[0]:+.3f} [{x[1]:+.3f}, {x[2]:+.3f}]"
        words = {}
        for title, t, x in (("RULE W, FreeSurfer lesion load", "whole", B.LESION), ("Second measure, UC Davis lesion volume", "wmh", B.UCD),
                            ("Described, lesion load's own part", "own", B.LESION), ("Described, right lateral ventricle", "whole", "ST96SV")):
            lines.append(title)
            for w in (512, *STEPS):
                r = d[str(w)][t]
                j = r["names"].index(x)
                for h in ("both", "one"):
                    q = r[h]
                    word = B.word(q["delta"][j], q["lo"][j], q["hi"][j])
                    if h == "both":
                        words[w, t, x] = word
                    lines.append(f"  {w:3d} units, {h:4s}: contrastive {q['R'][j]:.3f}, autoencoder {q['A'][j]:.3f}, delta "
                                 f"{iv([q[k][j] for k in ('delta', 'lo', 'hi')])}{': ' + word if h == 'both' else ''}")
                b = r["both"]
                lines.append("       seeds, both: contrastive " + ", ".join(f"{s[j]:.3f}" for s in b["R_seeds"]) + "; autoencoder "
                             + ", ".join(f"{s[j]:.3f}" for s in b["A_seeds"]) + f"; image {b['image'][j]:.3f}")
        same = [w for w in STEPS if words[w, "whole", B.LESION] == words[512, "whole", B.LESION]]
        lines.append("ACROSS WIDTHS: " + ("width does not change the answer" if len(same) == len(STEPS) else
                     "the word differs at " + ", ".join(str(w) for w in STEPS if w not in same) + " units"))
        for t in ("whole", "own"):
            for w in (512, *STEPS):
                r = d[str(w)][t]
                for h in ("both", "one"):
                    m = r[h]["mean"]
                    lines.append(f"Described, mean over {m['measures']} measures ({t}), {w} units, {h}: contrastive {m['R']:.3f}, autoencoder "
                                 f"{m['A']:.3f}, delta {iv([m[k] for k in ('delta', 'lo', 'hi')])}")
        for name, t, x in (("mean of 192 measures", "whole", "mean"), ("lesion load", "whole", B.LESION), ("UC Davis volume", "wmh", "mean")):
            for w in (512, *STEPS):
                e = d[str(w)][t]["extra"][x]
                lines.append(f"Described, {name}, {w} units: each at its best way {e['best_R']:.3f} / {e['best_A']:.3f}, {iv(e['best'])}; "
                             f"contrastive one scan - autoencoder both {iv(e['one_R_minus_both_A'])}; against 512: contrastive "
                             f"{iv(e['R_minus_512'])}, autoencoder {iv(e['A_minus_512'])}, lead {iv(e['lead_minus_512'])}")
    text = "\n".join(lines) + "\n"
    if out:
        Path(out).write_text(text)
    print(text, end="")
    return miss <= B.TOL


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    for cmd in ("read", "gate"):
        r = sub.add_parser(cmd)
        r.add_argument("out")
        r.add_argument("--width", type=int, choices=list(STEPS), required=True)
        r.add_argument("--table", choices=B.TABLES if cmd == "read" else ("whole", "own"), required=True)
        r.add_argument("--code", choices=("R", "A"), required=True)
        r.add_argument("--ref281")
        if cmd == "read":
            r.add_argument("--how", choices=B.HOW, required=True)
        for flag in B.FLAGS:
            r.add_argument(flag, required=True)
    j = sub.add_parser("join")
    j.add_argument("out")
    for flag in ("--parts", "--parts512", "--ref281", "--ref288"):
        j.add_argument(flag, required=True)
    u = sub.add_parser("rule")
    u.add_argument("result")
    u.add_argument("--out")
    a = p.parse_args()
    {"read": read_cmd, "gate": gate_cmd, "join": join, "rule": lambda a: rule(a.result, a.out)}[a.cmd](a)


if __name__ == "__main__":
    main()
