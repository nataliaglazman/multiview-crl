"""Stage 348's trial on made-up people and codes (no real data):  python trial348.py FOLDER   (PYTHONPATH as in trial348.sh)

1. Codes with a known shared part, a known part of each run's own, a part only one scan shows and a part that changes between training and new people:
   the measures must return what was put in.
2. The whole path (every part, the join, the rule, the recount) on files laid out as on the cluster."""
import json
import subprocess
import sys
from argparse import Namespace
from pathlib import Path

import numpy as np

import bias304 as F
import graph331 as G
import seed_stability as S
import stable348 as O
import world318 as X
import world331 as W

root = Path(sys.argv[1])
H = Path(__file__).resolve().parent
N, NEW, D = 1121, 431, 40


def made(seed, own=0.0, view=0.0, lost=0.0, runs=3, units=512, noise=0.0):
    """{run: (2, people, units)}: D latent directions of falling strength. own, view and lost: the share of each direction's variance that is the run's own, one scan's own, and
    (new people only) replaced by the run's own."""
    r, n = np.random.default_rng(seed), N + NEW
    size, base, scan = 0.93 ** np.arange(D), r.standard_normal((n, D)), r.standard_normal((2, n, D))
    out = {}
    for s in range(runs):
        mine, extra, per = r.standard_normal((n, D)), r.standard_normal((n, D)), []
        for v in (0, 1):
            z = np.sqrt(1 - view) * base + np.sqrt(view) * scan[v]
            z = np.sqrt(1 - own) * z + np.sqrt(own) * mine
            z[N:] = np.sqrt(1 - lost) * z[N:] + np.sqrt(lost) * extra[N:]
            q = np.linalg.qr(r.standard_normal((units, D)))[0]
            per.append((z * size) @ q.T + noise * r.standard_normal((n, units)))
        out[s] = np.stack(per)
    return out


def scored(codes, shuffle=None):
    got = {}
    for i in codes:
        got[i], groups = O.one_run(codes, i, N, shuffle)
    return O.kind_of(got, tuple(codes), groups)


O.TOP = 100
S.BOOT = 200
counts = S.counts_of
S.counts_of = lambda n, boot=200, seed=S.BOOT_SEED: counts(n, boot, seed)
O.GROUPS = {"1-20": (0, 20), "1-5": (0, 5), "6-10": (5, 10), "11-20": (10, 20), "21-50": (20, 40), "51-100": (30, 40)}  # these codes have 40 directions
O.TOP = 40
say = lambda t, c: print(f"{t}: all {c['1-20']['kernel'][0]:.3f}, training {c['1-20']['train'][0]:.3f}, new {c['1-20']['new'][0]:.3f}, other scan {c['scans']['other scan, another run']['1-20'][0]:.3f}, same run "
                         f"{c['scans']['other scan, same run']['1-20'][0]:.3f}, weighted {c['weighted']['kernel'][0]:.3f}, CKA {c['cka']['all people'][0]:.3f}, {c['cka']['new people, unbiased'][0]:.3f}, shared at .5 {c['shared']['0.5']['kernel'][0]:.0f}", flush=True)
same, bs = scored(made(1))
say("the same content in every run (1 expected)", same)
assert same["1-20"]["kernel"][0] > 0.99 and same["scans"]["other scan, another run"]["1-20"][0] > 0.99 and same["shared"]["0.9"]["kernel"][0] == 40
# a run's own share of .2: the other run knows .8 of a direction, and sees it through its own .2, so .8 * .8 = .64 can be predicted
half, bh = scored(made(2, own=0.2))
say("a fifth of every direction is the run's own (.64 expected)", half)
assert abs(half["1-20"]["kernel"][0] - 0.64) < 0.04 and abs(half["1-20"]["new"][0] - 0.64) < 0.05 and abs(half["scans"]["other scan, same run"]["1-20"][0] - 1) < 0.02
scan = scored(made(3, view=0.2))[0]
say("a fifth of every direction is one scan's own (1 in the same scan, .64 across)", scan)
assert scan["1-20"]["kernel"][0] > 0.99 and abs(scan["scans"]["other scan, another run"]["1-20"][0] - 0.64) < 0.04 and abs(scan["scans"]["other scan, same run"]["1-20"][0] - 0.64) < 0.04
drop = scored(made(4, lost=0.2))[0]
say("new people only: a fifth is the run's own (training 1; new 1 - 2 x (1 - sqrt(.8) x sqrt(.8)) = .6 expected)", drop)
assert drop["1-20"]["train"][0] > 0.99 and abs(drop["1-20"]["new"][0] - 0.6) < 0.05
noise = scored(made(5), 348)[0]
say("people shuffled (0 expected)", noise)
assert all(O.NOISE[0] <= x <= O.NOISE[1] for x in noise["1-20"]["values"]) and abs(noise["cka"]["new people, unbiased"][0]) < 0.05
gap = O.compare(same, half, bs, bh, "1-20")
assert O.word(gap).startswith("CLEAR DIFFERENCE, contrastive") and O.word(O.compare(same, same, bs, bs, "1-20")) == "NO DIFFERENCE THAT COUNTS"
for v, w in ((([0.03, 0.01, 0.05], True), "CLEAR"), (([0.03, 0.01, 0.05], False), "CANNOT"), (([0.03, -0.01, 0.05], True), "CANNOT"), (([0.02, 0.01, 0.031], True), "CANNOT"), (([0.02, 0.01, 0.029], True), "NO DIFF"),
             (([-0.04, -0.05, -0.03], True), "CLEAR DIFFERENCE, autoencoder")):
    assert O.word({"gap": v[0], "apart": v[1]}).startswith(w), (v, w)
print("PART 1 PASSES", flush=True)

# --- the whole path ---------------------------------------------------------------------------------------------------
adni, r = root / "adni", np.random.default_rng(6)
O.GROUPS, O.TOP = {"1-20": (0, 20), "1-5": (0, 5), "6-10": (5, 10), "11-20": (10, 20), "21-50": (20, 50), "51-100": (50, 100)}, 100
G.STUDIES = 40
for kind in O.RUNS:
    if kind in O.SHUFFLED:
        continue
    for s in O.RUNS[kind]:
        f, step = O.path(adni, kind, s)
        if f.exists():
            continue
        f.parent.mkdir(parents=True, exist_ok=True)
        z = np.stack([np.tanh(X.Z @ r.standard_normal((6, 512)) * 0.7) + (0.6 if kind in ("Qe", "P1e", "Qt", "P1t", "P6") else 0.3) * r.standard_normal((430, 512)) for _ in (0, 1)])
        X.P.save(f.parent, f.stem, {"train": z[:, :250], "val": z[:, 250:350], "test": z[:, 350:]}, X.IDS, {"step": step, "made": "up"})
(adni / "stage348").mkdir(exist_ok=True), (adni / "stage348/late_ok").write_text("made up")
measures = [x for x in W.NAMES if x.endswith("SV")][:10] + ["ST128SV"]
(root / "measures.json").write_text(json.dumps({"measures": [{"name": x} for x in dict.fromkeys(measures)]}))
parts, rest = root / "parts", {x: "" for x in ("bank2", "anchors", "freesurfer", "manifest", "demographics", "apoe", "plasma", "mmse", "tables146", "tables173", "ashs")}
parts.mkdir(exist_ok=True)
O.FILES = {}
for which in ("main", "late"):
    O.files_cmd(Namespace(which=which, adni=str(adni)))
with W.tables():
    for test, kind, x in O.parts("main") + O.parts("late"):
        a = Namespace(out=str(parts / f"{test}_{kind}_{x}.npz"), kind=kind, run=x, how=x, adni=str(adni), measures=str(root / "measures.json"), **rest)
        (O.agree_cmd if test == "agree" else O.read_cmd)(a)
# the saved bias and graph parts, in the format of stages 328, 339 and 344
order = F.measures_of(root / "measures.json")
for kind, (b, g) in O.SAVED.items():
    for how in O.HOWS:
        with np.load(parts / f"read_{kind}_{how}.npz") as d:
            r2, f1 = d["r2"], d["f1"]
        for x in (b, g):
            (adni / x).mkdir(parents=True, exist_ok=True)
        for i in range(6):
            u = 1 - r2[:, None, i::6]
            np.savez(adni / b / f"bias_{kind}_{how}_{i}of6.npz", names=order[i::6], labels=[f"{kind}_s{s}" for s in O.OLD], ways=["as now", "same settings", "a tenth", "a hundredth"], unread=u, bias=np.repeat(u[:, None], 4, axis=1) * 0.6)
        np.savez(adni / g / f"graph_{kind}_{'both' if how == 'side' else how}_0of1.npz", score=np.repeat(f1[:, None], 3, axis=1))
O.join(Namespace(out=str(root / "result.json"), parts=str(parts), adni=str(adni), measures=str(root / "measures.json")))
O.REPEAT = {k: json.loads((root / "result.json").read_text())["codes"][k]["1-20"]["kernel"][0] for k in O.REPEAT}
O.NOISE = (-1.0, 1.0)  # 430 people are too few for this bar; part 1 tests it at the real number
O.rule(root / "result.json", root / "rule.txt")
assert "FAILS" not in (root / "rule.txt").read_text() and "THE RULE" in (root / "rule.txt").read_text()
second = lambda f: subprocess.run([sys.executable, str(H / "recount348.py"), str(f), "--parts", str(parts)], capture_output=True, text=True)
got = second(root / "result.json")
print(got.stdout, got.stderr[-1500:])
assert got.returncode == 0 and "RECOUNT AGREES" in got.stdout
bad = json.loads((root / "result.json").read_text())
bad["codes"]["Qe"]["21-50"]["kernel"][1] += 1e-4
(root / "bad.json").write_text(json.dumps(bad))
assert second(root / "bad.json").returncode == 1
bad = json.loads((root / "result.json").read_text())
bad["codes"]["E512"]["1-20"]["kernel"][0] += 0.01
(root / "bad.json").write_text(json.dumps(bad))
O.rule(root / "bad.json", root / "bad.txt")
assert "NOTHING IS RULED" in (root / "bad.txt").read_text() and "THE RULE" not in (root / "bad.txt").read_text()
for f in [root / "result.json", root / "rule.txt", *parts.glob("*")]:
    assert b"made_up_" not in f.read_bytes(), f"{f} holds a person's ID"
print("TRIAL DONE")
