"""Stage 354's trial on made-up people and codes (no real data):  python trial354.py FOLDER   (PYTHONPATH as in trial354.sh)"""
import csv
import json
import subprocess
import sys
from argparse import Namespace
from pathlib import Path

import numpy as np

import seed_stability as S
import split354 as P
import stable348 as O
import world318 as X
import world331 as W

root, H = Path(sys.argv[1]), Path(__file__).resolve().parent
N, NEW, D = 1121, 431, 40
counts = S.counts_of
S.counts_of = lambda n, boot=200, seed=S.BOOT_SEED: counts(n, boot, seed)


def made(seed, own=0.0, view=0.0, learned=False, runs=2, units=256, site=None):
    """{run: (2, people, units)}: D directions of falling strength. view: the share only one scan shows (the same in every run); own: the run's own share (the same in both scans).
    learned: training people's two scans match exactly, new people's do not (a memorised match). site: a setting's shift shared by both scans and all runs."""
    r, n = np.random.default_rng(seed), N + NEW
    size, base, scan = 0.93 ** np.arange(D), r.standard_normal((n, D)), r.standard_normal((2, n, D))
    w = np.full((n, 1), view)
    if learned:
        w[:N] = 0
    push = 0 if site is None else r.standard_normal((site.max() + 1, D))[site] * 1.2
    out = {}
    for s in range(runs):
        mine, per = r.standard_normal((n, D)), []
        for v in (0, 1):
            z = np.sqrt(1 - own) * (np.sqrt(1 - w) * base + np.sqrt(w) * scan[v]) + np.sqrt(own) * mine + push
            per.append((z * size) @ np.linalg.qr(r.standard_normal((units, D)))[0].T)
        out[s] = np.stack(per)
    return out


def scored(codes, shuffle=False, modes=("new", "inside new")):
    return P.summed(P.split(codes, N, modes, shuffle)[0], tuple(codes), modes)[0]


def expect(name, o, w, learned=False, modes=("new", "inside new")):
    d, r = scored(made(sum(map(ord, name)), o, w, learned), False, modes), (1 - o) * (1 - w) + o
    raw, top = ((1 - o) * (1 - w)) ** 2, r**2
    print(f"{name}", flush=True)
    for mode in modes:
        want = {"plain": (1 - o) ** 2, "raw": raw, "ceiling": top, "ratio": raw / top, "left-over share": 1 - r * (1 - w), "equal noise": 1 - r, "R share": 1 - r**2}
        if learned and mode == "new":  # S is read as if the scans matched: S = the other scan's component, so its error is 2w
            want = {"plain": 1, "raw": 1 - 2 * w, "ceiling": 1 - 2 * w, "ratio": 1}
        m = d[mode]
        s = m["S"]["by variance"]
        got = {"plain": m["Y"]["by variance"]["raw"][0], "raw": s["raw"][0], "ceiling": s["ceiling"][0], "ratio": s["ratio"][0], "left-over share": m["pieces"]["left-over share"][0], "equal noise": m["scan-specific, equal noise"][0], "R share": m["R share of Y"][0]}
        print(f"  {mode:10s} " + ", ".join(f"{k} {got[k]:.3f} ({v:.3f})" for k, v in want.items()), flush=True)
        slack = 0.09 if mode == "inside new" else 0.05
        loose = {"raw": 0.15, "ceiling": 0.15} if mode == "inside new" else {}  # 345 people fit less well; raw and ceiling lose the same, so the ratio must not
        assert all(abs(got[k] - v) < loose.get(k, slack) for k, v in want.items()), (name, mode)
        c = m["canonical"]
        assert all(abs(q["runs"][0] - want["plain"]) < 0.12 for q in c), (name, mode, c)
    return d


print("expected values in brackets")
expect("the same content everywhere", 0, 0)
expect("a fifth is one scan's own", 0, 0.2)
expect("a fifth is the run's own", 0.2, 0)
expect("a fifth of each", 0.2, 0.2, False, P.MODES)
expect("two fifths are one scan's own", 0, 0.4)
expect("the match holds in training people only", 0, 0.2, True)
noise = scored(made(9), True, ("new",))["new"]["shuffled"]
print("people shuffled (not above +.03):", {k: [round(x, 3) for x in v] for k, v in noise.items()}, flush=True)
assert noise["S"][2] <= 0.03
where = np.random.default_rng(3).integers(0, 8, N + NEW)
shifted = made(10, 0.3, 0.0, site=where)
left, share = P.cleaned(shifted, np.eye(8)[where], N)
a, b = (scored(x, False, ("new",))["new"]["Y"]["by variance"]["raw"][0] for x in (shifted, left))
print(f"a setting shared by scans and runs: agreement {a:.3f}, removed {b:.3f} (.49 expected), it predicted {share:.3f} of the code", flush=True)
assert a > 0.55 and abs(b - 0.49) < 0.05 and share > 0.3
print("PART 1 PASSES", flush=True)

# --- the whole path ---------------------------------------------------------------------------------------------------
adni, parts, r = root / "adni", root / "parts", np.random.default_rng(6)
parts.mkdir(parents=True)
for kind in P.KINDS:
    for s in O.RUNS[kind]:
        f, step = O.path(adni, kind, s)
        if f.exists():
            continue
        f.parent.mkdir(parents=True, exist_ok=True)
        z = np.stack([np.tanh(X.Z @ r.standard_normal((6, 512)) * 0.7) + (0.6 if kind in ("Qe", "P1e", "P6") else 0.3) * r.standard_normal((430, 512)) for _ in (0, 1)])
        X.P.save(f.parent, f.stem, {"train": z[:, :250], "val": z[:, 250:350], "test": z[:, 350:]}, X.IDS, {"step": step, "made": "up"})
P.LATE, O.FILES = {}, {k: {s: __import__("hashlib").sha256(O.path(adni, k, s)[0].read_bytes()).hexdigest()[:12] for s in O.RUNS[k]} for k in P.KINDS}
P.files_cmd.__globals__["O"].FILES = {**O.FILES, "R1e": O.FILES["R6"], "P1e": O.FILES["P6"]}
P.files_cmd(Namespace(adni=str(adni)))
ids = np.concatenate(O.load(adni, "Se")[2]).astype(str)
bank = root / "bank"
bank.mkdir()
for part, a, b in (("train", 0, 250), ("val", 250, 350), ("test", 350, 430)):
    np.save(bank / f"{part}_ids.npy", ids[a:b])
    for v in ("t1", "flair"):
        np.save(bank / f"{part}_{v}.npy", r.standard_normal((b - a, 12, 12, 12)).astype(np.float16))
name = lambda i, x: f"{100 + i % 5}_S_{1000 + i}_{x}_{i % 3}_20200101000000_{i}_RAS.nii.gz"
with open(root / "manifest.csv", "w", newline="") as f, open(root / "anchors.csv", "w", newline="") as g:
    m, t = csv.writer(f), csv.writer(g)
    m.writerow(["subject", "t1_file", "flair_file", "excluded", "group"]), t.writerow(["subject", "t1_file", "flair_file", "pair_gap_days", "phase", "field_strength"])
    for i, s in enumerate(ids[:-7]):  # seven people without labels
        m.writerow([s, name(i, "MPRAGE"), name(i, "FLAIR"), 0, "CN"]), t.writerow([s, name(i, "MPRAGE"), name(i, "FLAIR"), 0, "ADNI3" if i % 2 else "ADNI2", "3.0"])
P.design_cmd(Namespace(out=str(root / "design.npz"), adni=str(adni), manifest=root / "manifest.csv", anchors=root / "anchors.csv", bank2=str(bank), jobs=2))
before = {"codes": {}}
for kind in P.KINDS:
    got = {}
    for s in O.RUNS[kind]:
        O.agree_cmd(Namespace(kind=kind, run=str(s), adni=str(adni), out=str(root / "agree.npz")))
        with np.load(root / "agree.npz") as d:
            got[s], groups = {k: d[k] for k in d.files}, d["groups"].astype(str).tolist()
    before["codes"][kind] = O.kind_of(got, O.RUNS[kind], groups)[0]
(root / "before.json").write_text(json.dumps(before))
measures = [x for x in W.NAMES if x.endswith("SV")][:10] + ["ST128SV"]
(root / "measures.json").write_text(json.dumps({"measures": [{"name": x} for x in dict.fromkeys(measures)]}))
rest = {x: "" for x in ("bank2", "anchors", "freesurfer", "manifest", "demographics", "apoe", "plasma", "mmse", "tables146", "tables173", "ashs")}
assert len(P.listed()) == 28
with W.tables():
    for test, kind, x in P.listed():
        if test == "split":
            P.split_cmd(Namespace(out=str(parts / f"split_{kind}_{x}.npz"), kind=kind, variant=x, adni=str(adni), design=str(root / "design.npz")))
        else:
            P.read_cmd(Namespace(out=str(parts / f"read_{kind}.npz"), kind=kind, adni=str(adni), measures=str(root / "measures.json"), **rest))
P.join(Namespace(out=str(root / "result.json"), parts=str(parts)))
P.NOISE = 1.0
P.rule(root / "result.json", root / "before.json", root / "rule.txt")
text = (root / "rule.txt").read_text()
assert "FAILS" not in text and "THE RULE" in text
second = lambda f: subprocess.run([sys.executable, str(H / "recount354.py"), str(f), "--parts", str(parts)], capture_output=True, text=True)
got = second(root / "result.json")
print(got.stdout, got.stderr[-1500:])
assert got.returncode == 0 and "RECOUNT AGREES" in got.stdout
bad = json.loads((root / "result.json").read_text())
bad["split"]["labels"]["Qe"]["new"]["S"]["by variance"]["ratio"][1] += 1e-4
(root / "bad.json").write_text(json.dumps(bad))
assert second(root / "bad.json").returncode == 1
before["codes"]["U2"]["1-20"]["values"][0] += 1e-4
(root / "bad.json").write_text(json.dumps(before))
P.rule(root / "result.json", root / "bad.json", root / "bad.txt")
assert "NOTHING IS RULED" in (root / "bad.txt").read_text()
for g, w in ((dict(gap=[0.04, 0.01, 0.05], apart=True), "CLEAR DIFFERENCE, contrastive"), (dict(gap=[0.04, 0.01, 0.05], apart=False), "CANNOT"), (dict(gap=[-0.01, -0.02, 0.0], apart=True), "NO DIFF")):
    assert P.word({**g, "lower ceiling": 0.5}).startswith(w) and P.word({**g, "lower ceiling": 0.1}).startswith("NOT READ")
for f in [root / "result.json", root / "rule.txt", *parts.glob("*")]:
    assert b"made_up_" not in f.read_bytes(), f"{f} holds a person's ID"
print("TRIAL DONE")
