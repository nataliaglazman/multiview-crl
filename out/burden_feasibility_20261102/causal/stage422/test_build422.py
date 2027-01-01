"""build422.py on made-up people (stage 227's stand-in world: FLAIRs two voxels off their T1; one person held back).   python test_build422.py OUT"""

import json
import shutil
import sys
from argparse import Namespace
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "stage227"), str(HERE.parents[1]), str(HERE.parents[3])]
import build422 as K  # noqa: E402
import test_bank227 as T  # noqa: E402

out = Path(sys.argv[1])
shutil.rmtree(out, ignore_errors=True)
out.mkdir(parents=True)
orig, aligned, labels, old = T.world(out)
adni = out / "adni"
adni.mkdir()
old.rename(adni / K.OLD)
(adni / K.OLD / "manifest.csv").write_text("x\n")
(adni / "stage384/local").mkdir(parents=True)
np.savez(adni / "stage384/local/people.npz", rows=np.arange(5, 11), held=np.array([0, 1, 1, 1, 1, 1], bool))
once = out / "once"
first = [s for sp in K.SPLITS for s in T.SPLIT[sp] if s not in T.HELD]
for s in first:
    (once / s / "t2").mkdir(parents=True)
    shutil.copy(aligned / s / "t2" / f"{s}_FLAIR.nii.gz", once / s / "t2")
a = Namespace(adni=str(adni), once=str(once), aligned=str(aligned), original=str(orig), labels=str(labels), out=str(out / "report"), workers=2)


def stops(words, change, undo):
    change()
    try:
        K.build(a)
    except SystemExit as e:
        assert words in str(e), e
    else:
        raise AssertionError(words)
    assert not (adni / K.NEW).exists()
    undo()


x = np.load(adni / K.OLD / "val_flair.npy")
stops("G1", lambda: np.save(adni / K.OLD / "val_flair.npy", x + np.float16(0.05)), lambda: np.save(adni / K.OLD / "val_flair.npy", x))
s = first[0]
stops("twice-resampled", lambda: (once / s).rename(out / "aside"), lambda: (out / "aside").rename(once / s))
K.build(a)
r = json.loads((out / "report/bank.json").read_text())
assert r["flair"]["train"] == {"one step": 5, "unaligned": 1} and r["G1"] == {"people": 11, "equal": 11}, r
assert r["G2"]["unaligned_rows_equal"] == [1, 1] and r["G2"]["aligned_rows_left_equal"] == [0, 10], r["G2"]
assert r["brain_overlap"]["new"][0] > r["brain_overlap"]["old"][0]
new = adni / K.NEW
for sp in K.SPLITS:
    t1, fl = np.load(new / f"{sp}_t1.npy"), np.load(new / f"{sp}_flair.npy")
    before = np.load(adni / K.OLD / f"{sp}_flair.npy")
    assert (new / f"{sp}_t1.npy").is_symlink() and np.array_equal(t1, np.load(adni / K.OLD / f"{sp}_t1.npy"))
    for i, who in enumerate(T.SPLIT[sp]):
        assert np.array_equal(fl[i], before[i]) if who in T.HELD else np.array_equal(fl[i] != 0, t1[i] != 0)
try:
    K.build(a)
except SystemExit as e:
    assert "exists already" in str(e)
print("BUILD TEST PASSES")
