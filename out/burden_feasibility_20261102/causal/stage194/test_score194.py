"""Stage 194's builder and scorer on stand-ins (small banks; no ADNI data).

0. The arm settings reach the renderer:
   - with A = 0, the temporal and thickness latents change no tissue, and the ventricle latent still does (with A = 1
     all three do);
   - with K = 1, the squash stays tanh, the nuisance fields change the tissue, and with the fields set to zero the
     tissue equals the main bank's (so K changes nothing else);
   - K = 2 renders as K = 1 with both fields doubled.
1. Small banks for every arm (64 training, 2 validation, 32 test subjects; the fixed reference uses the first 64
   training subjects, so S0's rows equal the stored main bank's first rows exactly):
   - S0 equals the stored bank's first rows;
   - the scorer runs end to end (amendment A1: each arm on its own test subjects), with the checks that need full
     size computed but not enforced (parity with stage 145 and the untouched check);
   - its rules print.
2. R194's verdicts at the line, on made-up reads.
3. redrawn_rows counts a changed row in its own arm only.

    python test_score194.py OUT_DIR
"""

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import build194 as BU  # noqa: E402
import score194 as S  # noqa: E402


def renderer_for(amp, k):
    BU.configure(amp, k)
    args = BU.B.run_args(0.4, causal=True)
    ds = BU.B.T.make_dataset(args, "test", 4)
    ds._inner.scm = BU.B.causal_scm(args.seed)
    BU.B.set_field(ds._inner.renderer, "off")
    BU.B.set_position(ds._inner.renderer, "fixed")
    return ds


def test_hooks():
    import torch

    base = renderer_for(1.0, 0.0)
    inner = base._inner
    d = inner._draw_pseudo_mri(inner.sample_seed_for(0))
    zero_d, zero_f = torch.zeros_like(d["z_deformation"]), torch.zeros_like(d["z_fissure"])

    def tissue(ds, zc, clean, zd=None, zf=None):
        t, _ = ds._inner.renderer.render_structure(zc, d["z_deformation"] if zd is None else zd,
                                                   d["z_fissure"] if zf is None else zf, "cpu", clean=clean,
                                                   z_lesion=d["z_lesion"])
        return t

    zc = d["z_content"].clone()
    shrunk = zc.clone()
    shrunk[5] += 1.0
    shrunk[6] -= 1.0
    vent = zc.clone()
    vent[1] += 1.0
    flat = renderer_for(0.0, 0.0)
    assert torch.equal(tissue(flat, zc, True), tissue(flat, shrunk, True)), "A = 0: temporal or thickness still acts"
    assert not torch.equal(tissue(flat, zc, True), tissue(flat, vent, True)), "A = 0: the ventricle stopped acting"
    assert not torch.equal(tissue(base, zc, True), tissue(base, shrunk, True)), "A = 1: temporal and thickness inert"
    assert torch.equal(tissue(base, zc, True), tissue(base, zc, True, zero_d, zero_f)), "S0 shows the nuisance fields"
    k1 = renderer_for(1.0, 1.0)
    assert k1._inner.renderer.content_squash == "tanh" and not k1._inner.clean_content
    assert not torch.equal(tissue(k1, zc, False), tissue(k1, zc, False, zero_d, zero_f)), "K = 1: no nuisance"
    assert torch.equal(tissue(k1, zc, False, zero_d, zero_f), tissue(base, zc, True)), "K = 1 changes more than fields"
    k2 = renderer_for(1.0, 2.0)
    assert torch.equal(tissue(k2, zc, False), tissue(k1, zc, False, 2 * d["z_deformation"], 2 * d["z_fissure"]))
    BU.configure(1.0, 0.0)
    print("hooks: A = 0 silences temporal and thickness only; K = 1 adds only the nuisance fields; K = 2 doubles them")


def test_end_to_end(out):
    banks = out / "banks"
    for arm, (amp, k) in S.ARMS.items():
        BU.build(banks / arm, amp, k, sizes=(64, 2, 32), workers=4)
    assert S.same_as_stored(banks / "s0", prefix=True), "the S0 stand-in differs from the stored bank's first rows"
    print("S0 stand-in equals the stored main bank's first rows (64 training, 32 test)")
    rep = S.score(out / "score.json", banks, jobs=8, prefix=True)
    S.rules(out / "score.json", out / "rules.txt")
    for part in ("checks", "reads", "redrawn", "variance_vs_s0", "r194"):
        assert part in rep, f"the report lacks {part}"
    assert set(rep["reads"]) == set(S.ARMS)
    assert rep["redrawn"]["s0"] == 0 and all(0 <= n <= 32 for n in rep["redrawn"].values())
    assert all(abs(v - 1) < 1e-6 for c in rep["variance_vs_s0"]["s0"].values() for v in c.values())
    print("end to end: passes;", rep["r194"]["verdict"], "(stand-in, n = 32)")


def made_up(values):
    """reads for arms s0-s3 and every crop and view: own = raw = values[(arm, crop, factor)], default .5."""
    reads = {}
    for a in ("s0", "s1", "s2", "s3"):
        for c, f in S.PAIRS:
            x = values.get((a, c, f), 0.5)
            for v in S.G.VIEWS:
                reads.setdefault(a, {}).setdefault(c, {}).setdefault(v, {})[f] = {"raw": x, "own": x}
    return reads


def test_verdicts():
    small = {("s1", "T", "temporal"): 0.09, ("s1", "T", "thickness"): 0.05, ("s1", "C", "thickness"): 0.099}
    both = {(a, c, f): x for (_, c, f), x in small.items() for a in ("s3",)}
    var = {("s2", c, f): x for (_, c, f), x in small.items()}
    cases = [
        (small, "effect size alone suffices"),
        ({**small, ("s1", "C", "thickness"): 0.10}, "neither, at these settings"),
        ({**small, ("s1", "T", "temporal"): 0.10}, "neither, at these settings"),
        (var, "other variation alone suffices"),
        ({**small, **var}, "either alone suffices"),
        (both, "both together"),
        ({}, "neither, at these settings"),
    ]
    for values, want in cases:
        got = S.verdict(made_up(values))
        assert got == want, f"{values}: {got}, wanted {want}"
    print("verdicts: pass at the line")


def test_common(out):
    banks = {}
    z = np.random.default_rng(194).standard_normal((40, 9)).astype(np.float32)
    for i, arm in enumerate(("s0", "s1", "s2")):
        (out / "zc" / arm).mkdir(parents=True, exist_ok=True)
        zi = z.copy()
        if arm == "s2":
            zi[7] += 1.0
        np.save(out / "zc" / arm / "test_zc.npy", zi)
        banks[arm] = out / "zc" / arm
    redrawn = S.redrawn_rows(banks)
    assert redrawn == {"s0": 0, "s1": 0, "s2": 1}, redrawn
    print("redrawn rows: a changed row is counted in its arm only")


if __name__ == "__main__":
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    test_hooks()
    test_verdicts()
    test_common(out)
    test_end_to_end(out)
    print("TEST SCORE194 PASSES")
    (out / "done.json").write_text(json.dumps({"passes": True}))
