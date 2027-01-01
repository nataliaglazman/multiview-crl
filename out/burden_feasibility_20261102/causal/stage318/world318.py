"""Made-up ADNI for stage 318's tests: 430 made-up people, codes written by stage 305's own writer, and stage 304's parts and result file made
by its own commands. No real data. Ten simulated studies a measure instead of 100 and two folds instead of five, to save time.

    python world318.py make FOLDER better|same           FOLDER/adni as the job finds it on the cluster
    python world318.py part2 FOLDER                      and what part 2's job needs besides
    python world318.py driver SCRIPT ARGS...             SCRIPT run as the job runs it, with the made-up tables in place of ADNI's
"""
import contextlib
import functools
import json
import runpy
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np

import bias304 as F
import both304 as B
import code_to_code as CC
import core281 as C
import score281 as S
import score305 as P

OLD, FOLDS = list(F.JOBS), CC.fold_list
N = {"train": 250, "val": 100, "test": 80}
IDS = {s: np.array([f"made_up_{s}_{i:03d}" for i in range(n)]) for s, n in N.items()}
PEOPLE = (IDS["train"], np.concatenate([IDS["val"], IDS["test"]]))
NAMES = ["ST9SV", F.VENT, "ST7SV", B.LESION, "ST5SV", "ST6SV", "ST8SV", "ST4SV"]
BEST = [B.LESION, "ST9SV", F.VENT, "ST5SV", "ST6SV", "ST8SV"]  # six, one for each chunk of the job
R0 = np.random.default_rng(318)
Z = R0.standard_normal((430, 6))
ROWS = np.sort(np.r_[R0.choice(250, 220, replace=False), 250 + R0.choice(180, 170, replace=False)])
Y = (Z @ np.array([[0, .5, .3, 1.], [1, 1, 0, 0], [0, 0, 1, .2], [0, 0, 0, .9], [.4, 0, 0, 0], [0, .3, 0, 0]]) + .3 * R0.standard_normal((430, 4)))[ROWS] * 3 + 7
Y = np.hstack([Y, (Z @ R0.standard_normal((6, 4)) * .4 + .5 * R0.standard_normal((430, 4)))[ROWS]])
COV = R0.standard_normal((len(ROWS), 2))


def code(seed, noise, units=64, hides=()):
    """(2, people, units): two regions of 32 units a scan by default; `hides` lists factors the code lacks."""
    r = np.random.default_rng(seed)
    z = Z * np.array([j not in hides for j in range(6)])
    return np.stack([np.tanh(z @ r.standard_normal((6, units)) * .7) + noise * r.standard_normal((430, units)) for _ in range(2)])


def codes(world):
    whole = {s: code(s, 1.0, hides=(3,)) for s in S.SEEDS}  # the whole-brain code misses one of the lesion's two factors
    return whole, whole if world == "same" else {s: code(100 + s, .5) for s in S.SEEDS}, {s: code(200 + s, 1.0, 12, (0,)) for s in S.SEEDS}


def reps_of(world):
    whole, _, ae = codes(world)
    rep = lambda x: ("code", x.shape[2], None, x[:, :250], x[:, 250:])
    return {**{f"Rstop_s{s}": rep(x) for s, x in whole.items()}, **{f"ae512_s{s}": rep(x) for s, x in ae.items()}, S.IMAGE: rep(code(9, 2., 6))}


def table(name, _ids, _a):
    return ([B.UCD], ROWS, Y[:, 3:4], COV, C.BOOT_SEED) if name == "wmh" else (list(NAMES), ROWS, Y, None, C.BOOT_SEED_FS)


@contextlib.contextmanager
def tables():
    with mock.patch.object(B, "table", table), mock.patch.object(F, "estimate", functools.partial(F.estimate, k=10)), mock.patch.object(F, "K", 10), \
            mock.patch.object(CC, "fold_list", lambda n: FOLDS(n, 2)):
        yield


def write(folder, label, x):
    folder.mkdir(parents=True, exist_ok=True)
    P.save(folder, label, {"train": x[:, :250], "val": x[:, 250:350], "test": x[:, 350:]}, IDS, {"made up": True})


def make(root, world):
    adni = Path(root) / "adni"
    whole, regional, _ = codes(world)
    for s in S.SEEDS:
        path = S.code_paths(adni)[0][f"Rstop_s{s}"]
        write(path.parent, path.stem, whole[s])
        write(adni / "stage305" / "joined", f"{P.ER}_s{s}", regional[s])
    write(adni / "stage305" / "joined", f"{P.RS3}_s0", np.concatenate([whole[s] for s in S.SEEDS], axis=2))
    out, parts, reps = adni / "stage304" / "bias", adni / "stage304" / "bias" / "parts", reps_of(world)
    parts.mkdir(parents=True)
    (adni / "measures.json").write_text(json.dumps({"measures": [{"name": x} for x in BEST]}))
    labels = lambda c: None if c == "true" else B.CODES[c if c in B.CODES else c[0]]
    with tables(), mock.patch.object(F, "load", lambda a: (reps, PEOPLE, labels(a.code))), mock.patch.object(F, "JOBS", OLD), \
            mock.patch.object(F, "gates", lambda *a: {"reads": {"not used": 0.}, "true": [0., 0.], "nothing": [1., 1.]}):
        for s, h, c in OLD:
            F.part_cmd(SimpleNamespace(out=parts / f"{s}_{h}_{c}_0of1.npz", set=s, how=h, code=c, measures=adni / "measures.json", chunk="0/1", image=None))
        (adni / "none.json").write_text(json.dumps({w: {"whole": 0} for w in ("256", "128")}))
        F.join(SimpleNamespace(out=out / "result.json", parts=parts, measures=adni / "measures.json", ref281="", refq=adni / "none.json", refw=adni / "none.json"))
        # stage 305's own reads of the regional code, one scan at a time, as its scorer makes them
        mine = {f"{P.ER}_s{s}": ("code", 64, None, x[:, :250], x[:, 250:]) for s, x in regional.items()}
        res = C.read_group(mine, ROWS, 250, Y, P.predict_blocks(), labels=list(mine), boot_seed=C.BOOT_SEED_FS)
        each = C.code_stats(res, list(mine))[0]
    (adni / "stage305" / "score.json").write_text(json.dumps({"anatomy": {"names": NAMES, "tables": {"whole": {"per_measure": {P.ER: each.tolist()}}}}}))
    return adni


def for_part2(root):
    """What part 2's job finds besides: stage 318's own parts of the regional code and stage 304's 84 measures in six files, one measure each here."""
    import bias318 as M

    adni = Path(root) / "adni"
    parts, old = adni / "stage318" / "parts", adni / "stage304" / "bias" / "parts"
    parts.mkdir(parents=True)
    flags = [y for f in B.FLAGS if f != "--adni" for y in (f, "none")]
    with tables():
        for s, h, n in (("best", "both", 6), ("two", "T1", 1), ("two", "FLAIR", 1)):
            for i in range(n):
                with mock.patch.object(sys, "argv", ["bias318.py", "part", str(parts / f"{s}_{h}_E_{i}of{n}.npz"), "--set", s, "--how", h, "--code", "E",
                                                     "--measures", str(adni / "measures.json"), "--chunk", f"{i}/{n}", "--adni", str(adni), *flags]):
                    M.main()
    whole = dict(np.load(old / "best_both_R_0of1.npz"))
    for i in range(6):
        np.savez(old / f"best_both_R_{i}of6.npz", **{k: v[..., i::6] if k in ("names", "price", "bias", "unread") else v for k, v in whole.items()})
    (old / "best_both_R_0of1.npz").unlink()


if __name__ == "__main__":
    if sys.argv[1] == "make":
        make(*sys.argv[2:4])
    elif sys.argv[1] == "part2":
        for_part2(sys.argv[2])
    else:
        sys.argv = sys.argv[2:]
        with tables():
            runpy.run_path(sys.argv[0], run_name="__main__")
