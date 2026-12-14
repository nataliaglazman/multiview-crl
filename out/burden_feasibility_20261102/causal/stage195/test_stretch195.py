"""Stage 195's stretch maps and scorer on stand-ins (no ADNI data).

0. prepare(): the background stays 0 and the brain moves up by 1.
1. Known stretches (amendment A1): a synthetic scan's registration image (blurred, sigma 1 voxel) registered to
   itself stretched by +2%, -2% and +5% about the grid's centre (cubic resampling). Inside the eroded brain, each
   mean log Jacobian must have the right sign and lie within .02 of 3 log(scale). This checks the sign ("above 0: the
   scan's tissue is larger than the template's") and the size.
2. End to end on stage 194's small stand-in banks (64 training, 32 test subjects): a template from 32 S0 training
   scans (one round), every arm's maps, and the scorer with its rules. The brain-size check is computed but not
   enforced at n = 32.
3. R195's verdicts at the line, on made-up reads.

    python test_stretch195.py OUT_DIR STANDIN_BANKS_DIR
"""

import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import score195 as SC  # noqa: E402
import stretch195 as ST  # noqa: E402

STORED = HERE.parents[1] / "bank_causal_nofield_fixedpos"


def test_prepare():
    x = np.zeros((4, 4, 4), np.float32)
    x[1:3, 1:3, 1:3] = [-0.5, 0.2]
    y = ST.prepare(x)
    assert (y[x == 0] == 0).all() and np.allclose(y[x != 0], x[x != 0] + 1)
    print("prepare: background 0, brain + 1")


def test_known_stretch(out):
    """Amendment A1: a scan's registration image (blurred) registered to itself stretched by +2%, -2% and +5%
    (cubic resampling): the mean log Jacobian inside the eroded brain has the right sign and lies within .02 of
    3 log(scale)."""
    from scipy import ndimage

    out.mkdir(parents=True, exist_ok=True)
    scan = np.asarray(np.load(STORED / "test_t1_04.npy", mmap_mode="r")[0], np.float32)
    image = ST.registration_image(scan)
    centre = (np.array(scan.shape) - 1) / 2
    template = out / "template.nii"
    ST.save(template, image)
    brain = scan != 0
    inner = ndimage.binary_erosion(brain, iterations=3)
    scales = (1.02, 0.98, 1.05)
    probes = [ndimage.affine_transform(image, np.eye(3) / s, offset=centre - centre / s, order=3) for s in scales]
    rows = list(ST.run_pool(template, brain, out, probes, 3, fn=ST.register_image))
    for s, (_, logjac, q) in zip(scales, rows):
        mean, want = float(logjac[inner].mean()), 3 * np.log(s)
        assert np.sign(mean) == np.sign(want) and abs(mean - want) < 0.02, (s, mean, want)
        print(f"known stretch {s}: mean log Jacobian {mean:+.3f} (true {want:+.3f}); correlation with the template "
              f"{q[0]:.3f} -> {q[1]:.3f}")


def test_end_to_end(out, standin):
    ST.TEMPLATE_N, ST.ROUNDS = 32, 1
    meta = ST.build_template(standin / "s0", out / "template", workers=16)
    print("stand-in template:", meta["history"])
    for arm in SC.ARMS:
        s = ST.register_bank(standin / arm, out / "template", out / "maps" / arm, workers=16)
        assert s["train"]["n"] == 64 and s["test"]["n"] == 32
    SC.BRAIN_CHECK, SC.FLOORED_MAX = -1.0, 1.0
    rep = SC.score(out / "score.json", out / "maps", jobs=8)
    SC.rules(out / "score.json", out / "rules.txt")
    for part in ("checks", "reads", "quality", "intensity_194", "r195", "redrawn"):
        assert part in rep, f"the report lacks {part}"
    assert rep["checks"]["finite"]
    print("end to end: passes;", rep["r195"]["verdict"], "(stand-in, n = 32); folded voxels",
          {a: f"{v:.3%}" for a, v in rep["checks"]["floored_fraction"].items()})


def test_verdicts():
    def made_up(t, tc, cc):
        reads = {"s1": {"T": {"temporal": {"own": t, "raw": t}, "thickness": {"own": tc, "raw": tc}},
                        "C": {"thickness": {"own": cc, "raw": cc}}}}
        return SC.verdict(reads)

    assert made_up(0.10, 0.10, 0.0) == "they recover ADNI-sized anatomy"
    assert made_up(0.10, 0.0, 0.099) == "partly (temporal)"
    assert made_up(0.099, 0.0, 0.12) == "partly (thickness)"
    assert made_up(0.099, 0.099, 0.0) == "they do not"
    print("verdicts: pass at the line")


if __name__ == "__main__":
    out, standin = Path(sys.argv[1]), Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    test_prepare()
    test_verdicts()
    test_known_stretch(out / "known")
    test_end_to_end(out, standin)
    print("TEST STRETCH195 PASSES")
