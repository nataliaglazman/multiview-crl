"""Stage 245's scorer on stand-ins: stage 243's stand-in worlds (1,019 subjects; banks built by adni_bank.py's own
functions; no ADNI data), each with its stage 243 report, reused as they are.
1. Helpers: the split adds up and its 1 mm-only part sums to zero in every 2 mm voxel; box_shares gives f = 0 on
   2 mm-only data, f near 7/8 on white noise with its own top 64 share near the white-noise reference, and a high own
   share on a planted 1 mm pattern; top() spans stage 156's pcs; the PNG writer round-trips; neighbour pairs match a
   brute-force count; the calls and what follows.
2. End to end, nothing planted: every gate passes (G1 reproduces the stand-in stage 243 anchor reads exactly; the split
   adds up); no 1 mm-only read reaches .035; avg245.npz holds only the named slices; the one-person PNG is written under
   one_person/ only; nothing returned holds a stand-in ID; the rules print.
3. Positive control: stage 243's planted world (a one-voxel checkerboard following the DGM own parts in one T1 box; 2 mm
   means cancel it): the 1 mm-only read of T1 DGM reaches .035 (R245 "carries") and FLAIR's does not.
4. The checks bite: a stopped stage 243 report, a moved stage 243 anchor read and other offsets each stop the job.

    python test_score245.py OUT_DIR [WORLDS_DIR]   (WORLDS_DIR: stage 243's test output, with null/ and planted/)
"""

import json
import os
import shutil
import subprocess
import sys
import time
import zlib
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
D = HERE.parents[1]
C = HERE.parent
sys.path[:0] = [str(HERE)] + [str(C / f"stage{s}") for s in (243, 235, 225, 223, 221, 218, 214, 213, 212, 190, 179,
                                                             156, 90)] + [
    str(D), str(D.parent / "regional_pilot_20261028" / "shim"), str(D.parents[1])]
import region_adni as R  # noqa: E402
import score245 as SC  # noqa: E402

T0 = time.time()
JOBS = 6
WORLDS = Path("/tmp/claude-9972/-home-ng24-projects-multiview-crl/774476b4-837d-4af9-bdf8-017b5dd3b602/scratchpad/"
              "test_score243")
ENV = dict(os.environ, PYTHONPATH=os.pathsep.join(p for p in sys.path if p), OMP_NUM_THREADS="1",
           MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")


def say(text):
    print(f"[{time.time() - T0:5.0f} s] {text}", flush=True)


def test_helpers():
    rng = np.random.default_rng(0)
    x = rng.standard_normal((5, 8 * 7))
    coarse, fine = SC.split_parts(x)
    assert np.allclose(np.repeat(coarse, 8, axis=1) + fine, x)
    assert np.abs(fine.reshape(5, 7, 8).sum(2)).max() < 1e-12, "the 1 mm-only part does not sum to zero per voxel"
    n, m = 300, 200
    flat = np.repeat(rng.standard_normal((n, m)), 8, axis=1)
    s = SC.box_shares("flat", flat, 1)
    assert s["f"] < 1e-12 and s["kept_fine"] is None and s["add_error"] < 1e-12, s
    s = SC.box_shares("noise", rng.standard_normal((n, 8 * m)), 2)
    assert abs(s["f"] - 7 / 8) < 0.02 and abs(s["own_fine"] - s["noise_own_fine"]) < 0.03, s
    planted = rng.standard_normal((n, 8 * m))
    planted += 6 * rng.standard_normal((n, 1)) * np.tile([1, -1, -1, 1, -1, 1, 1, -1], m)[None]
    s = SC.box_shares("planted", planted, 3)
    assert s["own_fine"] > s["noise_own_fine"] + 0.25 and s["kept_fine"] > 0.3, s
    tr = rng.standard_normal((90, 300))
    basis, _ = SC.top(tr - tr.mean(0))
    assert np.allclose(basis.T @ basis, np.eye(SC.K64), atol=1e-8), "the basis is not orthonormal"
    scores = R.pcs(tr, tr)
    assert np.allclose(np.abs(scores), np.abs((tr - tr.mean(0)) @ basis), atol=1e-3), "top() is not stage 156's pcs"
    img = rng.integers(0, 256, (7, 5, 3)).astype(np.uint8)
    path = Path(os.environ.get("TMPDIR", "/tmp")) / f"png_{os.getpid()}.png"
    SC.write_png(path, img)
    data = path.read_bytes()
    path.unlink()
    assert data[:8] == b"\x89PNG\r\n\x1a\n"
    idat = data.index(b"IDAT")
    size = int.from_bytes(data[idat - 4:idat], "big")
    raw = zlib.decompress(data[idat + 4:idat + 4 + size])
    back = np.frombuffer(raw, np.uint8).reshape(7, 1 + 5 * 3)[:, 1:].reshape(7, 5, 3)
    assert np.array_equal(back, img), "the PNG does not round-trip"
    dom = rng.random((6, 7, 5)) > 0.3
    pairs = SC.neighbour_pairs(dom)
    for ax in range(3):
        a = np.take(dom, range(0, dom.shape[ax] - 1), axis=ax) & np.take(dom, range(1, dom.shape[ax]), axis=ax)
        assert len(pairs[ax][0]) == a.sum(), ax
    share = SC.sharpness(rng.random((50, 3)) + 0.1)
    assert abs(sum(share["share_quantiles"][ax]["0.5"] for ax in SC.AXES) - 1) < 0.2
    assert SC.follows({"T1": {"MTL": "no", "DGM": "no"}, "FLAIR": {"MTL": "no", "DGM": "no"}}).startswith("this readout")
    assert "T1 DGM" in SC.follows({"T1": {"MTL": "no", "DGM": "carries"}, "FLAIR": {"MTL": "no", "DGM": "no"}})
    say("helpers: the split adds up; shares on 2 mm-only data, white noise and a planted pattern; top() = pcs; PNG; "
        "neighbour pairs; calls")


def run(world, out, rep243=None):
    box = next(iter(json.loads((world / "score.json").read_text())["voxels"]["anchors"]))
    argv = [sys.executable, str(HERE / "score245.py"), str(out), "--bank", str(world / "bank2"), "--bank1",
            str(world / "bank1"), "--work", str(world / "work"), "--parcels", str(world / "parcels212.npz"),
            "--rep243", str(rep243 or world / "score.json"), "--anchor-boxes", box, "--jobs", str(JOBS),
            "--subjects-from-bank"]
    return subprocess.run(argv, env=ENV, capture_output=True, text=True), box


def finished(world, out):
    if out.exists():
        shutil.rmtree(out)
    res, box = run(world, out)
    assert res.returncode == 0, res.stdout[-3000:] + res.stderr[-3000:]
    rules = subprocess.run([sys.executable, str(HERE / "score245.py"), "rules", str(out / "score.json"), "--summary",
                            str(out / "rules.txt")], env=ENV, capture_output=True, text=True)
    assert rules.returncode == 0, rules.stderr[-3000:]
    rep = json.loads((out / "score.json").read_text())
    assert "stopped" not in rep, rep["stopped"]
    for view in SC.VIEWS:
        assert rep["read_check"][view]["max_diff"] < 1e-9, rep["read_check"]
        assert rep["add_error"][view] < 1e-9, rep["add_error"]
        assert len(rep["shares"][view]) == rep["cells"]["boxes"]
    assert sorted(p.name for p in out.iterdir()) == ["avg245.npz", "one_person", "rules.txt", "score.json"]
    assert sorted(p.name for p in (out / "one_person").iterdir()) == ["one_person.png", "one_person.txt"]
    assert (out / "one_person" / "one_person.png").read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
    avg = np.load(out / "avg245.npz")
    want = {f"{k}|{box}" for k in ("mask", "domain")} | {f"{v}|{box}|{k}" for v in SC.VIEWS for k in
                                                        ("mean_1mm", "mean_2mm", "sd_1mm", "sd_2mm", "sd_fine")}
    assert set(avg.files) == want, sorted(set(avg.files) ^ want)
    shape = avg[f"mask|{box}"].shape
    assert all(avg[k].shape == shape and avg[k].ndim == 2 for k in avg.files)
    ids = [str(s) for s in np.load(world / "bank2" / "test_ids.npy", allow_pickle=True)[:3]]
    for f in ("score.json", "rules.txt", "avg245.npz", "one_person/one_person.txt"):
        blob = (out / f).read_bytes()
        assert not any(i.encode() in blob for i in ids) and b"_S_" not in blob, f"an ID-like string in {f}"
    text = (out / "rules.txt").read_text()
    assert "CALLS (R245" in text and "G1 T1" in text and "sharpness by direction" in text
    return rep, box, text


def test_null(worlds, out):
    rep, box, text = finished(worlds / "null", out / "null")
    reads = {f"{v} {g}": rep["fine_reads"][v][g] for v in SC.VIEWS for g in SC.GROUPS}
    assert max(reads.values()) < SC.MARGIN, reads
    assert all(c == "no" for v in rep["calls"].values() for c in v.values()), rep["calls"]
    sh = rep["shares"]["T1"][box]
    say(f"null world: every gate passes (anchor reads exact); 1 mm-only best-box reads " + ", ".join(
        f"{k} {x:+.3f}" for k, x in reads.items()) + f"; anchor f {sh['f']:.3f}, kept 2 mm part {sh['kept_coarse']:.3f}, "
        f"1 mm-only part {sh['kept_fine']:.3f}, own {sh['own_fine']:.3f} (noise {sh['noise_own_fine']:.3f})")
    print(text, flush=True)


def test_planted(worlds, out):
    rep, box, text = finished(worlds / "planted", out / "planted")
    f = rep["fine_anchor_reads"]
    assert rep["calls"]["T1"]["DGM"] == "carries" and f["T1"][box]["DGM"] >= SC.MARGIN, (rep["calls"], f)
    assert rep["fine_reads"]["FLAIR"]["DGM"] < SC.MARGIN and rep["calls"]["FLAIR"]["DGM"] == "no", rep["fine_reads"]
    assert rep["follows"].startswith("the 1 mm-only detail carries")
    assert rep["shares"]["T1"][box]["f"] > rep["shares"]["FLAIR"][box]["f"]
    say(f"positive control: 1 mm-only read of T1 DGM {rep['fine_reads']['T1']['DGM']:+.3f} (anchor "
        f"{f['T1'][box]['DGM']:+.3f}) -> carries; FLAIR DGM {rep['fine_reads']['FLAIR']['DGM']:+.3f} -> no; anchor f T1 "
        f"{rep['shares']['T1'][box]['f']:.3f} against FLAIR {rep['shares']['FLAIR'][box]['f']:.3f}")


def expect_stop(worlds, out, rep, words):
    path = out / "rep243.json"
    out.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(rep))
    res, _ = run(worlds / "null", out / "stop", path)
    text = res.stdout + res.stderr
    assert res.returncode != 0 and words in text, (words, text[-2000:])
    assert words in json.loads((out / "stop" / "score.json").read_text())["stopped"]
    shutil.rmtree(out / "stop")


def test_checks_bite(worlds, out):
    base = json.loads((worlds / "null" / "score.json").read_text())
    expect_stop(worlds, out, {"stopped": "a stand-in failure"}, "stopped report")
    moved = json.loads(json.dumps(base))
    key = next(k for k in moved["anchors"]["corrected"] if k.startswith("T1_1mm|") and k.count("|") == 1)
    moved["anchors"]["corrected"][key]["MTL"] += 0.01
    expect_stop(worlds, out, moved, "G1")
    other = json.loads(json.dumps(base))
    other["offsets"] = [0, 0, 0]
    expect_stop(worlds, out, other, "G2: the banks' offsets")
    say("checks bite: a stopped stage 243 report, a moved anchor read and other offsets each stop the job")


def main(out, worlds=WORLDS):
    out, worlds = Path(out), Path(worlds)
    for w in ("null", "planted"):
        assert (worlds / w / "score.json").exists() and (worlds / w / "bank1").exists(), f"no stand-in world {w}"
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    test_helpers()
    test_null(worlds, out)
    test_planted(worlds, out)
    test_checks_bite(worlds, out / "bite")
    say("TEST SCORE245 PASSES")


if __name__ == "__main__":
    main(*(sys.argv[1:] or ["/tmp/test_score245"]))
