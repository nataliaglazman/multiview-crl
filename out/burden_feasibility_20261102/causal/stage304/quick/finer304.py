"""Stage 304, quick check V (rules in causal/stage304/NOTES.md, written before this code or any result). V1: does the contrastive code read
lesion load better when trained on 1 mm scans than on 2 mm scans? V2: is its one-scan lead due to the loss (stage 251's pair, which differs only
in the loss)? both304.py's tables, reader and resamples, unchanged. Nothing is trained. Group results only: no subject ID, no per-person value.

  python finer304.py read PART.npz --code R1|A1|A2|E|P --table T --how H <stage 281's input flags>                 # cluster
  python finer304.py gate PART.json --code C --table whole|own --ref281 F <the same flags>                          # cluster
  python finer304.py join OUT.json --parts DIR --partsq DIR --ref281 F --ref290 F --ref251 F                        # cluster
  python finer304.py rule OUT.json [--out TXT]
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np

import both304 as B
import core281 as C
import score281 as S

SEEDS = (42, 1, 2)
STEPS = {"R1": (16000, 10000, 12000), "A1": (48000, 48000, 46000), "A2": (44000, 46000, 38000), "E": (20000,) * 3, "P": (20000,) * 3}
FILES = {
    "R1": "stage290/exports/adni_n4_192_codebatch_predict0_c512_20k_j3_aeenc5_scanonly_s{s}_step{k}k.npz",
    "A1": "stage290/exports/adni_n4_192_codebatch_predict0_c512_48k_j3_aeenc5_scanonly_amigo_s{s}_step{k}k.npz",
    "A2": "stage290/exports/adni_n4_96_codebatch_predict0_c512_48k_j3_aeenc_scanonly_amigo_s{s}_step{k}k.npz",
    "E": "stage251/exports/adni_n4_96_codebatch_predict0_c512_20k_j3_aeenc_s{s}.npz",
    "P": "stage251/exports/adni_n4_96_codebatch_predict0_c512_20k_j3_aerecon_s{s}.npz",
}
FULL = {"R": "contrastive 2 mm", "A": "autoencoder 2 mm", "R1": "contrastive 1 mm", "A1": "contrastive 1 mm + AMIGO", "A2": "contrastive 2 mm + AMIGO",
        "E": "pair, contrastive loss", "P": "pair, rebuilding loss"}
PAIRS = (("R1", "R"), ("A1", "R"), ("A2", "R"), ("A1", "A2"), ("A1", "R1"), ("E", "P"), ("R", "A"))
WAYS = (*B.HOW, "one")
HALF = 0.081  # half of the .162 one-scan lead of stage 281's pair


def labels(code):
    return B.CODES[code] if code in ("R", "A") else [f"{code}_s{s}" for s in SEEDS]


def code_paths(root, code):
    return {f"{code}_s{s}": Path(root) / FILES[code].format(s=s, k=k // 1000) for s, k in zip(SEEDS, STEPS[code])}


def recorded_step(path):
    with np.load(path) as d:
        return json.loads(str(d["meta"])).get("step") if "meta" in d.files else None


def load(a):
    """One model's three codes. R_stop's seed 42 is loaded first, so its people and their order are required of every file."""
    import adni_anchors as A

    codes, first = code_paths(a.adni, a.code), "Rstop_s42"
    for (lab, p), k in zip(codes.items(), STEPS[a.code]):
        step = recorded_step(p)
        assert step in (None, k), f"{lab} records step {step}, not {k}"
        assert step == k or a.code in "EP", f"{lab} records no step"
    reps, ids = A.representations({first: str(S.code_paths(a.adni)[0][first]), **{k: str(p) for k, p in codes.items()}}, {}, [], None)
    reps.pop(first)
    assert list(reps) == labels(a.code) and all(int(r[1]) == 512 for r in reps.values()), "wrong files or width"
    return reps, ids


def readable_of(ref281, t, names):
    old = {f["name"]: f["image_readable_old"] for f in json.loads(Path(ref281).read_text())["freesurfer"][t]["features"]}
    return np.array([old[x] for x in names])


def read_cmd(a):
    t0 = time.time()
    reps, ids = load(a)
    names, rows, y, cov, seed = B.table(a.table, ids, a)
    r2, boot, held = B.read(reps, rows, len(ids[0]), y, cov, seed, a.how, labels(a.code))
    np.savez(a.out, code=a.code, table=a.table, how=a.how, names=names, r2=r2, boot=boot, held=held, n=len(rows))
    print(f"READ {a.code} {a.table} {a.how}: {len(names)} measures, {held} held out, {time.time() - t0:.0f} s", flush=True)


def gate_cmd(a):
    """The recorded one-scan mean (its reader settings: core281's old grid), recomputed from the same files."""
    import score260

    reps, ids = load(a)
    names, rows, y, _, seed = B.table(a.table, ids, a)
    score260.RECORD.clear()
    res = C.read_group(reps, rows, len(ids[0]), y, C.predict_k("old"), labels=labels(a.code), boot_seed=seed)
    m = S.m_of(res, labels(a.code), readable_of(a.ref281, a.table, names))
    Path(a.out).write_text(json.dumps({"code": a.code, "table": a.table, "M": m}))
    print(f"GATE {a.code} {a.table}: M {m:.6f}", flush=True)


def wanted(code, t, ref290, ref251):
    if code in "EP":
        return ref251["anatomy"][t]["M"][{"E": "E512", "P": "P512"}[code]]["heldout"]["point"]
    side, group = {"R1": ("R1stop", "1mm"), "A1": ("A1stop", "1mm"), "A2": ("A2stop", "2mm")}[code]
    return ref290["groups"][group]["anatomy"][t]["M"][side]["heldout"]["point"]


def join(a):
    ref290, ref251 = (json.loads(Path(p).read_text()) for p in (a.ref290, a.ref251))
    out = {"gate": [], "tables": {}}
    for c in STEPS:
        for t in ("whole", "own"):
            g = json.loads((Path(a.parts) / f"gate_{c}_{t}.json").read_text())
            want = wanted(c, t, ref290, ref251)
            out["gate"].append({**g, "recorded": want, "miss": abs(g["M"] - want)})
    for t in B.TABLES:
        got, some = {}, None
        for c in FULL:
            for h in B.HOW:
                p = Path(a.partsq) / f"{t}_{h}_{c}.npz" if c in ("R", "A") else Path(a.parts) / f"{c}_{t}_{h}.npz"
                with np.load(p) as d:
                    x = {k: d[k] for k in ("names", "r2", "boot", "held", "n")}
                some = some or x
                assert all(np.array_equal(x[k], some[k]) for k in ("names", "held", "n")) and len(x["r2"]) == 3, (c, t, h)
                got[c, h] = x["r2"].astype(np.float64), x["boot"].astype(np.float64)
            got[c, "one"] = tuple((got[c, "T1"][i] + got[c, "FLAIR"][i]) / 2 for i in (0, 1))
        names = [str(x) for x in some["names"]]
        keep = None if t == "wmh" else readable_of(a.ref281, t, names)
        med = {k: (np.median(v[0], 0), np.median(v[1], 0)) for k, v in got.items()}
        r = {"names": names, "n": int(some["n"]), "held": int(some["held"]), "readable": None if keep is None else keep.tolist(), "codes": {}, "pairs": {}}
        for c in FULL:
            r["codes"][c] = {h: {"r2": med[c, h][0].tolist(), "seeds": got[c, h][0].tolist(),
                                 "mean": None if keep is None else float(med[c, h][0][keep].mean())} for h in WAYS}
        for x, y in PAIRS:
            r["pairs"][f"{x}-{y}"] = q = {}
            for h in WAYS:
                p, b = med[x, h][0] - med[y, h][0], med[x, h][1] - med[y, h][1]
                lo, hi = np.percentile(b, [2.5, 97.5], axis=0)
                q[h] = {"delta": p.tolist(), "lo": lo.tolist(), "hi": hi.tolist()}
                if keep is not None:
                    d = b[:, keep].mean(1)
                    q[h]["mean"] = [float(p[keep].mean()), *(float(v) for v in np.percentile(d, [2.5, 97.5]))]
        out["tables"][t] = r
    Path(a.out).write_text(json.dumps(out))
    print("JOINED; largest gate miss", max(g["miss"] for g in out["gate"]), flush=True)


def word_v1(delta, lo, hi, m=C.MARGIN):
    return "1 mm reads lesions better" if delta >= m and lo > 0 else "1 mm reads them worse" if delta <= -m and hi < 0 else "no clear difference"


def word_v2(delta, lo, hi, m=C.MARGIN):
    gives, small = delta >= m and lo > 0, hi < HALF
    return ("the loss gives part of the lead" if gives and small else "the loss gives a lead" if gives else
            "the loss does not explain the lead" if small else "unclear")


def rule(path, out=None):
    d = json.loads(Path(path).read_text())
    miss = max(g["miss"] for g in d["gate"])
    L = [f"Gate: largest miss against the recorded one-scan means {miss:.6f}: {'PASS' if miss <= B.TOL else 'FAIL, nothing is read'}"]
    if miss <= B.TOL:
        def line(t, x, pair, h):
            r = d["tables"][t]
            j, q, (a, b) = r["names"].index(x), r["pairs"][pair][h], pair.split("-")
            v = tuple(q[k][j] for k in ("delta", "lo", "hi"))
            return v, f"{FULL[a]} {r['codes'][a][h]['r2'][j]:.3f}, {FULL[b]} {r['codes'][b][h]['r2'][j]:.3f}, delta {v[0]:+.3f} [{v[1]:+.3f}, {v[2]:+.3f}]"

        for title, t, x in (("RULE V1, FreeSurfer lesion load, both scans", "whole", B.LESION), ("Second measure, UC Davis lesion volume, both scans", "wmh", B.UCD)):
            v, s = line(t, x, "R1-R", "both")
            L.append(f"{title}: {s}: {word_v1(*v).upper()}")
        v, s = line("whole", B.LESION, "E-P", "one")
        L.append(f"RULE V2, FreeSurfer lesion load, one scan: {s}: {word_v2(*v).upper()}")
        for title, t, x in (("FreeSurfer lesion load", "whole", B.LESION), ("Lesion load's own part", "own", B.LESION), ("UC Davis lesion volume", "wmh", B.UCD),
                            ("Right lateral ventricle", "whole", "ST96SV")):
            r = d["tables"][t]
            j = r["names"].index(x)
            L.append(f"\nDescribed, {title} (T1 / FLAIR / one / both)")
            for c in FULL:
                q = r["codes"][c]
                L.append(f"  {FULL[c]:26s} " + " / ".join(f"{q[h]['r2'][j]:.3f}" for h in ("T1", "FLAIR", "one", "both"))
                         + "; seeds, both " + ", ".join(f"{s[j]:.3f}" for s in q["both"]["seeds"]) + "; seeds, one " + ", ".join(f"{s[j]:.3f}" for s in q["one"]["seeds"]))
            for a, b in PAIRS:
                L.append(f"  {FULL[a]} - {FULL[b]}: " + "; ".join(
                    f"{h} {r['pairs'][f'{a}-{b}'][h]['delta'][j]:+.3f} [{r['pairs'][f'{a}-{b}'][h]['lo'][j]:+.3f}, {r['pairs'][f'{a}-{b}'][h]['hi'][j]:+.3f}]"
                    + (f" {B.word(*(r['pairs'][f'{a}-{b}'][h][k][j] for k in ('delta', 'lo', 'hi')))}" if (a, b) == ("E", "P") else "") for h in ("T1", "FLAIR", "one", "both")))
        for t in ("whole", "own"):
            r = d["tables"][t]
            keep = np.array(r["readable"])
            L.append(f"\nDescribed, mean over {keep.sum()} readable measures ({t}) (T1 / FLAIR / one / both)")
            L += [f"  {FULL[c]:26s} " + " / ".join(f"{r['codes'][c][h]['mean']:.3f}" for h in ("T1", "FLAIR", "one", "both")) for c in FULL]
            for a, b in PAIRS:
                L.append(f"  {FULL[a]} - {FULL[b]}: " + "; ".join("{} {:+.3f} [{:+.3f}, {:+.3f}]".format(h, *r["pairs"][f"{a}-{b}"][h]["mean"]) for h in ("one", "both")))
            j = r["names"].index(B.LESION)
            for a, b in PAIRS:
                L.append(f"  lesion load's change ranks (1 = largest gain), {FULL[a]} - {FULL[b]}: " + "; ".join(
                    f"{h} {int((np.array(r['pairs'][f'{a}-{b}'][h]['delta'])[keep] > r['pairs'][f'{a}-{b}'][h]['delta'][j]).sum()) + 1} of {keep.sum()}" for h in ("one", "both")))
    text = "\n".join(L) + "\n"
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
        r.add_argument("--code", choices=list(STEPS), required=True)
        r.add_argument("--table", choices=B.TABLES if cmd == "read" else ("whole", "own"), required=True)
        r.add_argument("--ref281")
        if cmd == "read":
            r.add_argument("--how", choices=B.HOW, required=True)
        for flag in B.FLAGS:
            r.add_argument(flag, required=True)
    j = sub.add_parser("join")
    j.add_argument("out")
    for flag in ("--parts", "--partsq", "--ref281", "--ref290", "--ref251"):
        j.add_argument(flag, required=True)
    u = sub.add_parser("rule")
    u.add_argument("result")
    u.add_argument("--out")
    a = p.parse_args()
    {"read": read_cmd, "gate": gate_cmd, "join": join, "rule": lambda a: rule(a.result, a.out)}[a.cmd](a)


if __name__ == "__main__":
    main()
