"""Stage 366: the whole path (parts, gate, join, rules) on world331's made-up people. No real data.   python trial366.py FOLDER [PROCS]
Worlds: helps = the whole-brain codes hold content the regions lack; noise = they hold nothing; size = they are one more copy of the regions' kind."""
import json
import sys
from argparse import Namespace
from multiprocessing import get_context
from pathlib import Path

import numpy as np

import bias304 as F
import one350 as N
import one366 as T
import score305 as SC
import score281 as S
import world318 as X
import world331 as W

root, F.K = Path(sys.argv[1]), 30
O, M = T.O, T.M
measures = [x for x in W.NAMES if x.endswith("SV")][:17] + ["ST128SV"]
measures = list(dict.fromkeys(measures))
FLAGS = {k: "" for k in ("bank2", "anchors", "freesurfer", "manifest", "demographics", "apoe", "plasma", "mmse", "tables146", "tables173", "ashs")}


def code(which, r):
    """(2 scans, 430 people, 512 units): the named columns of the made-up people's six traits, plus traits of the run's own, mixed; each scan with its own noise."""
    own = r.standard_normal((430, 12))
    z = np.concatenate([X.Z[:, which] * 1.5, own], 1) if len(which) else own
    mix = r.standard_normal((z.shape[1], 512))
    return np.stack([z @ mix + 2.5 * r.standard_normal((430, 512)) for _ in range(2)]).astype(np.float32)


def make(world, adni):
    r = np.random.default_rng([366, len(world)])
    regions, whole = [0, 1, 2, 3], {"helps": [2, 3, 4, 5], "noise": [], "size": [0, 1, 2, 3]}[world]
    for s in S.SEEDS:
        X.write(adni / "stage305/joined", f"{SC.ER}_s{s}", code(regions, r))
        path = adni / SC.R_STOP.format(s=s, k=SC.R_STOPS[s] // 1000)
        X.write(path.parent, path.stem, code(whole, r))
    X.write(adni / "stage350/joined", "W16_s0", code(whole, r))


def run(job):
    out, k, h, c, adni, old = job
    a = Namespace(cmd="bias", out=str(out), kind=k, how=h, chunk=c, measures=str(root / "measures.json"), adni=str(adni), w16=str(adni / "stage350/joined/W16_s0.npz"), **FLAGS)
    (N.part if old else T.part)(a)


root.mkdir(parents=True, exist_ok=True)
(root / "measures.json").write_text(json.dumps({"measures": [{"name": x} for x in measures]}))
said = {}
for world in ("helps", "noise", "size"):
    adni = root / world / "adni"
    parts, saved = adni / "stage366/parts", adni / "stage350/parts"
    make(world, adni)
    parts.mkdir(parents=True), saved.mkdir(parents=True)
    name = lambda k, h, c: f"{O.name_of('bias', k, h, c)}.npz"
    jobs = [(saved / name(k, h, c), k, h, c, adni, True) for k, h, c in T.PARTS if k in T.SAVED] + [(parts / name(k, h, c), k, h, c, adni, False) for k, h, c in T.PARTS]
    with W.tables(), get_context("fork").Pool(int(sys.argv[2]) if len(sys.argv) > 2 else 3) as pool:
        pool.map(run, jobs, chunksize=1)
    result = root / world / "result.json"
    args = Namespace(out=str(result), parts=str(parts), adni=str(adni), measures=str(root / "measures.json"))
    T.join(args)
    print(f"\n######## {world}")
    assert T.rule(result, root / world / "rule.txt") == 0
    d = json.loads(result.read_text())
    said[world] = T.verdict(d)
    # a hand count of the two main gaps, from the part files
    for h, s in (("side", "both scans"), ("one", "one scan")):
        z = {}
        for k in ("E", "EW", "EE"):
            rows = [np.concatenate([np.load(parts / name(k, x, f"{i}/6"))["bias"][:, M.WAYS.index(M.GENTLE)] for i in range(6)], -1).mean(-1) for x in (("T1", "FLAIR") if h == "one" else (h,))]
            z[k] = np.median(np.mean(rows, 0), 0)
        for r in ("E", "EE"):
            gap = z[r] - z["EW"]
            assert np.abs(np.r_[gap[0], np.quantile(gap[1:], [0.025, 0.975])] - d["pairs"][f"{r}; EW; {s}; {len(measures) and 84} measures; {M.GENTLE}"]["delta"]).max() < 1e-12
# a joined arm is really the two codes, person by person, and the shuffled one is not
from both304 import block
adni = root / "helps/adni"
w16 = str(adni / "stage350/joined/W16_s0.npz")
arms = {k: T.load(adni, k, w16)[0] for k in T.NAMES}
for s in S.SEEDS:
    for h, c in (("T1", 512), ("FLAIR", 512)):
        e, r, ew, ex, es = (block(arms[k][f"{k}_s{s}"], h) for k in ("E", "R", "EW", "EX", "ES"))
        assert np.array_equal(ew, np.hstack([e, r])) and np.array_equal(es, np.hstack([e, block(arms["W16"]["W16_s0"], h)])) and np.array_equal(ex[:, :c], e)
        assert not np.array_equal(ex[:, c:], r) and np.array_equal(np.sort(ex[:250, c:], 0), np.sort(r[:250], 0)) and np.array_equal(np.sort(ex[250:, c:], 0), np.sort(r[250:], 0))
assert list(arms["EE"]) == ["EE_s42_s1", "EE_s42_s2", "EE_s1_s2"]
# a changed saved number stops the reading, and no joined number is written
path = root / "size/adni/stage350/parts" / "bias_E_T1_0of6.npz"
d = dict(np.load(path)); d["bias"] = d["bias"] + 1e-4; np.savez(path, **d)
T.join(Namespace(out=str(root / "bad.json"), parts=str(root / "size/adni/stage366/parts"), adni=str(root / "size/adni"), measures=str(root / "measures.json")))
assert set(json.loads((root / "bad.json").read_text())) == {"measures", "gate"} and T.rule(root / "bad.json", root / "bad.txt") == 1
print(said)
assert said["helps"][:2] == ("JOINED LEAVES LESS BIAS", "THE WHOLE-BRAIN CODE IS THE REASON, NOT THE SIZE")
assert said["noise"][0] != "JOINED LEAVES LESS BIAS" and "no joined gain" in said["noise"][1]
assert "NOT THE SIZE" not in said["size"][1]
print("TRIAL DONE")
