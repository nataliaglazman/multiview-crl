"""Stage 256's code on stand-ins: no ADNI data, and SimCLR is a network with random weights.

basics   the rule at its thresholds; heads256's loss is stage 213's, value and gradient; read_cross is core235's corrected
         readout when every fold has the same code; a head's codes and weights do not change when the people of its fold
         are altered; on made-up features whose two scans share plenty, trained heads keep what both show and lose what
         only T1 shows.
mixed    the whole job, run as a script at ADNI's 1,019 people on stand-in banks cut by adni_bank.py's own functions. Two boxes
         hold a one-voxel checkerboard that 2 mm means cancel, so only the network sees it. One follows the MTL own parts in
         both scans, the other the DGM own parts in T1 alone (FLAIR's follows nothing); a T1-only blob shows the T1
         components DGM less well. SimCLR's features lead the T1 components on both. The two-view code must hold the lead
         on MTL and not on DGM, and the rule must say so. Then gates G1 to G5 each stop the job.

    python test_score256.py basics|mixed OUT_DIR       (OUT_DIR must not exist; it is removed at the end)
Each part's last line names it and the checksums of the code it ran; submit_s256.sh wants both for its own files.
"""

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "stage252")]
import test_score252 as T2  # noqa: E402  (sets the study's paths; its stand-in grid, writers and networks)
import torch  # noqa: E402
import adni_bank as B  # noqa: E402
import box_infonce as X213  # noqa: E402
import core235 as K  # noqa: E402
import crop_gate as G  # noqa: E402
import heads256 as H  # noqa: E402
import nets252 as N  # noqa: E402
import region_adni as R  # noqa: E402
import score190 as S90  # noqa: E402
import score212 as SC2  # noqa: E402
import score218 as S8  # noqa: E402
import score223 as SC3  # noqa: E402
import score235 as S35  # noqa: E402
import score252 as Z  # noqa: E402
import score256 as SC  # noqa: E402

say, SPLITS, GRID, RES1, RES2, BOXES, DEVICE = T2.say, T2.SPLITS, T2.GRID, T2.RES1, T2.RES2, T2.BOXES, T2.DEVICE
ENV = dict(T2.ENV, PYTHONPATH=os.pathsep.join(p for p in sys.path if p))
BLOB = 0.85  # the share of the DGM factor's variance that the T1 components' blob holds


# --- basics ----------------------------------------------------------------------------------------------------------


def test_rule():
    def seed(own, t1, low=0.001):
        return {g: {"own": {"gain": own, "interval": [low, 1]}, "t1": {"gain": t1, "interval": [0.001, 1]}} for g in SC.GROUPS}

    good, short, crosses = seed(0.03, 0.03), seed(0.0299, 0.2), seed(0.2, 0.2, low=-0.001)
    for seeds, kept in (((good, good, short), True), ((good, short, short), False), ((good, good, good), True),
                        ((good, crosses, short), False), ((seed(0.2, 0.0299), good, crosses), False)):
        v = SC.verdict(dict(zip(SC.SEEDS, seeds)))
        assert v["MTL"]["kept"] is kept and v["DGM"]["kept"] is kept, (v, kept)
        assert ("not kept" in SC.words(v)) is not kept
        assert ("training SimCLR itself" in SC.follows(v)) is kept
    say("rule: .03 above both with both intervals above zero, in two of three seeds")


def test_read_cross():
    rng = np.random.default_rng(0)
    n = 300
    f, base = rng.standard_normal((n, 32)), rng.standard_normal((n, 5))
    y = f[:, :3] @ rng.standard_normal((3, 4)) + base[:, :1] + rng.standard_normal((n, 4))
    splits = K.outer_splits(n)
    honest, u = K.honest_targets(base, y, splits), K.base_oof(base, y, splits)
    one = K.corrected_reads(f, honest, u, splits)
    cross = SC.read_cross("x", [f] * 5, honest, u, splits)[SC.DESIGN]
    assert max(np.abs(a - b).max() for a, b in zip(one, cross)) < 1e-12
    other = [f if k != 2 else rng.standard_normal((n, 32)) for k in range(5)]
    moved = np.abs(SC.read_cross("x", other, honest, u, splits)[SC.DESIGN][0] - one[0]).max(1) > 1e-9
    assert set(np.flatnonzero(moved)) == set(splits[2][1]), "a fold's code moved another fold's predictions"
    say("read_cross: the corrected readout when every fold has one code; each fold's code moves only its own held people")


def made_up(people=1200, boxes=6, seed=0):
    """Features of 16 latents that both scans show and 4 that only T1 shows; every channel is noisy."""
    g = torch.Generator().manual_seed(seed)

    def draw(*shape):
        return torch.randn(shape, generator=g)

    both, t1 = draw(boxes, people, 16), draw(boxes, people, 4)
    x = torch.stack([both @ draw(boxes, 16, 128) + t1 @ draw(boxes, 4, 128), both @ draw(boxes, 16, 128)])
    return x + draw(*x.shape), both, t1


def test_loss():
    g = torch.Generator().manual_seed(1)
    a, b = (torch.randn(5, 64, 32, generator=g, dtype=torch.float64) for _ in range(2))
    b = b + 0.7 * a
    a.requires_grad_()
    (loss, rate), (theirs, _) = H.match(a, b), X213.infonce(a, b)
    mine, other = (torch.autograd.grad(v, a)[0] for v in (loss, theirs))
    assert abs(float(loss - theirs)) < 1e-9 and float((mine - other).abs().max()) < 1e-9 * float(other.abs().max())
    assert torch.equal(rate, X213.top1(a, b)) and (H.TAU, H.UNITS, H.BATCH) == (X213.TAU, 32, 64)
    say("loss: heads256's is stage 213's, value, gradient and match rate")


def test_heads():
    x, both, t1 = made_up()
    folds = [np.arange(i, 1000, 5) for i in range(5)]
    made = H.crossfit(x, folds, 42, DEVICE)
    altered = x.clone()
    altered[:, :, folds[0]] = 100 * torch.randn_like(altered[:, :, folds[0]])
    again = H.crossfit(altered, folds[:1], 42, DEVICE)[0]
    rest = np.setdiff1d(np.arange(x.shape[2]), folds[0])
    assert np.array_equal(again[0][:, :, rest], made[0][0][:, :, rest])
    assert all(torch.equal(a, b) for a, b in zip(again[1].values(), made[0][1].values()))
    fit, held = H.people_of(folds[0], x.shape[2], 4200)
    assert len(fit) + len(held) + len(folds[0]) == x.shape[2] and len(held) == 100

    def read(codes, latent):
        """The latent's R2 from the T1-side codes on the fold's unseen people, linear, the mean over the boxes."""
        got = []
        for c, y in zip(codes[0], latent.numpy()):
            a = np.linalg.lstsq(np.column_stack([c[rest], np.ones(len(rest))]), y[rest], rcond=None)[0]
            p = np.column_stack([c[folds[0]], np.ones(len(folds[0]))]) @ a
            got.append(1 - ((y[folds[0]] - p) ** 2).mean(0) / y[folds[0]].var(0))
        return float(np.mean(got))

    start = H.untrained(x, rest, 42, DEVICE)
    reads = {k: (read(start, v), read(made[0][0], v)) for k, v in (("both", both), ("t1", t1))}
    assert reads["both"][1] > 0.95 and reads["t1"][0] > 0.8 and reads["t1"][1] < 0.3, reads
    for _, _, r in made:
        assert r["top1"] > SC.MATCH * r["chance"] and r["fit"] + r["held"] + r["unseen"] == x.shape[2], r
    say(f"heads: the fold's people change nothing in its head; on unseen people, untrained -> trained, the T1-side code reads "
        f"what both scans show at {reads['both'][0]:.2f} -> {reads['both'][1]:.2f} and what only T1 shows at "
        f"{reads['t1'][0]:.2f} -> {reads['t1'][1]:.2f}; match rates "
        f"{min(r['top1'] for _, _, r in made):.2f}-{max(r['top1'] for _, _, r in made):.2f}, best at steps "
        f"{sorted(r['step'] for _, _, r in made)}")


# --- the stand-in world ----------------------------------------------------------------------------------------------


def build(out):
    """Both banks, the table, the boxes, stage 218's stand-in codes and stand-in reports of stages 235 and 252."""
    rng = np.random.default_rng(256)
    n, groups = sum(SPLITS.values()), R.column_groups()
    ids = [f"stand{i:04d}" for i in range(n)]
    k = sum(len(c) for c in groups.values())
    latent, own = rng.standard_normal((n, 6)), {g: rng.standard_normal(n) for g in SC.RULE_GROUPS}
    z = latent @ rng.standard_normal((6, k)) + 0.7 * rng.standard_normal((n, k))
    for g, f in own.items():
        z[:, groups[g]] += 1.2 * f[:, None]
    z = G.standardized(z)

    c = (np.indices(GRID, np.float32) - (np.array(GRID, np.float32)[:, None, None, None] - 1) / 2) / 27.5
    ball = (c ** 2).sum(0) < 0.8 ** 2
    whole = B.centre_box(B.block_mean(ball.astype(np.float32), np.ones(GRID, bool), 2)[0], RES2)
    domain = B.centre_box(B.block_mean(ball.astype(np.float32), ball, 2)[1], RES2).astype(bool)
    labels = R.geometric(domain, BOXES)
    fine, full = T2.on_input_grid(labels), T2.on_input_grid(np.where(whole > 0.999, 1, 0)) == 1
    checker = (-1.0) ** np.indices(GRID).sum(0)
    waves = np.stack([np.cos(np.pi * (j + 1) * c[j % 3] + j) for j in range(6)])
    centre = np.argwhere((fine == 1) & full).mean(0)
    blob = np.exp(-((np.indices(GRID, np.float32) - centre[:, None, None, None]) ** 2).sum(0) / (2 * 5 ** 2))
    parts = np.concatenate([waves, blob[None], np.stack([checker * ((fine == b) & full) for b in (0, 1)])]).astype(np.float32)

    def strength(f):
        return 2 + 0.6 * f

    shown = {"t1": (own["MTL"], own["DGM"]), "flair": (own["MTL"], rng.standard_normal(n))}
    seen = {"t1": T2.noisy(rng, own["DGM"], BLOB), "flair": rng.standard_normal(n)}  # the blob: how much of DGM it shows
    banks = {v: {1: np.empty((n, *(RES1,) * 3), np.float16), 2: np.empty((n, *(RES2,) * 3), np.float16)} for v in shown}
    for view, seed in (("t1", 1), ("flair", 2)):
        r = np.random.default_rng(seed)
        mix, template = r.standard_normal((6, 6)), 3 + 3 * T2.smooth(r, GRID, 5)
        mix = np.linalg.qr(mix)[0] * 6 ** 0.5  # even, so that every latent shows in both scans
        for i in range(n):
            w = np.concatenate([0.4 * latent[i] @ mix, [0.8 * seen[view][i]], [strength(f[i]) for f in shown[view]]])
            x = template + np.tensordot(w.astype(np.float32), parts, 1) + 0.3 * r.standard_normal(GRID, np.float32)
            for side, res in ((1, RES1), (2, RES2)):
                banks[view][side][i] = T2.T90.bank_scans((x * ball)[None], ball, side, res)[0]
    for side, res in ((1, RES1), (2, RES2)):
        T2.T90.write_bank(out / f"bank{side}", ids, {v: banks[v][side] for v in banks}, side, res)
    (out / "work").mkdir()
    np.savez(out / "work" / "inputs.npz", z=z)
    np.savez_compressed(out / "parcels212.npz", **{SC.SET: labels, "domain": domain})

    (out / "codes218").mkdir()
    cut = np.cumsum([0, *SPLITS.values()])
    for s in SC.SEEDS:  # codes that hold the shared latents only
        r, arrays = np.random.default_rng(s), {}
        for v in SC.VIEWS:
            code = np.stack([latent @ r.standard_normal((6, 32)) + r.standard_normal((n, 32)) for _ in range(BOXES)], 1)
            for sp, a, b in zip(SPLITS, cut, cut[1:]):
                arrays[f"{sp}_{v}"], arrays[f"{sp}_ids"] = code[a:b].astype(np.float32), np.array(ids[a:b])
        np.savez(out / "codes218" / f"s{s}_160k.npz", **arrays)
    T2.export(out / "nets", {"simclr": T2.seeded("simclr", 1)})
    published(out)


def published(out, work="work", suffix=""):
    """Stand-in reports of stages 235 and 252, read by those stages' own functions."""
    from joblib import Parallel, delayed

    z, _, _, _ = R.load_work(out / work)
    groups = R.column_groups()
    lay = S35.Layout(z, T2.own_parts(z), groups, K.outer_splits(len(z)))
    p = np.load(out / "parcels212.npz")
    named, domain = SC2.parcel_names(SC.SET, p[SC.SET]), p["domain"]
    where = R.bank_index(out / "bank2")
    people = list(where)

    def reads(pairs):
        got = Parallel(n_jobs=T2.JOBS)(delayed(Z.read_one)(c, tr, rows, lay.honest, lay.u, lay.splits) for c, (tr, rows) in pairs.items())
        res = {g["name"]: g for g in got}
        return {g: {"read": S35.family(lay, list(pairs), res, SC.DESIGN, g)[0]} for g in SC.GROUPS}

    dom, flat = SC3.masked_voxels(out / "bank2", domain, "t1"), p[SC.SET][domain]
    rows = np.concatenate([dom[s] for s in SPLITS])
    t1 = reads({c: (dom["train"][:, flat == b], rows[:, flat == b]) for c, b in named.items()})
    own = {s: S8.load_view(out / "codes218" / f"s{s}_160k.npz", "t1", out / "bank2", people, where) for s in SC.SEEDS}
    codes = {s: reads({c: (own[s][:, b], own[s][:, b]) for c, b in named.items()}) for s in SC.SEEDS}
    win = Z.Window(p[SC.SET], domain, S90.grid_offsets(out / "bank1", out / "bank2"), RES1, N.STEP, N.SIDES)
    f, _ = Z.extract("simclr", out / "nets", out / "bank1", win, N.LEVELS["resenc"], DEVICE)
    f = {sp: np.stack([x[:, :, win.box["4mm"] == b].astype(np.float32).mean(2) for b in named.values()]) for sp, x in f["4mm"].items()}
    every = np.concatenate([f[sp] for sp in SPLITS], 1)
    net = reads({c: (f["train"][b], every[b]) for c, b in named.items()})
    (out / f"stage235{suffix}.json").write_text(json.dumps({"stage": 235, "comparisons": {SC.DESIGN: {
        "R223a": t1, "D218": {g: {str(s): codes[s][g] for s in SC.SEEDS} for g in SC.GROUPS}}}}))
    (out / f"stage252{suffix}.json").write_text(json.dumps({"stage": 252, "reads": {"simclr 4mm averaged": {
        g: net[g]["read"] for g in SC.GROUPS}}}))


def run(out, name="score.json", bank1="bank1", bank2="bank2", work="work", c235="stage235.json", c252="stage252.json",
        codes="codes218", nets="nets"):
    argv = [sys.executable, str(HERE / "score256.py"), str(out / name)]
    for k, v in (("bank", bank2), ("bank1", bank1), ("work", work), ("parcels", "parcels212.npz"), ("cached235", c235),
                 ("cached252", c252), ("codes218", codes), ("nets", nets), ("keep", "keep")):
        argv += [f"--{k}", str(out / v)]
    return subprocess.run([*argv, "--jobs", str(T2.JOBS), "--subjects-from-bank"], env=ENV, capture_output=True, text=True)


def test_mixed(out):
    out.mkdir(parents=True)
    build(out)
    say("mixed world built")
    res = run(out)
    assert res.returncode == 0, res.stdout[-3000:] + res.stderr[-3000:]
    text = subprocess.run([sys.executable, str(HERE / "score256.py"), "rules", str(out / "score.json"), "--summary",
                           str(out / "rules.txt")], env=ENV, capture_output=True, text=True, check=True).stdout
    rep = json.loads((out / "score.json").read_text())
    assert "stopped" not in rep and rep["people"] == 1019 and rep["margin"] == SC.MARGIN, rep.get("stopped")
    off = max(abs(p - q) for c in rep["read_check"].values() for p, q in c.values())
    assert len(rep["read_check"]) == 5 and off < 1e-3, rep["read_check"]
    for s in map(str, SC.SEEDS):
        for g in SC.GROUPS:
            for key, other in (("own", f"own s{s}"), ("t1", SC.T1)):
                assert abs(rep["comparisons"][s][g][key]["gain"] - (rep["reads"][f"code s{s}"][g] - rep["reads"][other][g])) < 1e-12
    assert "_S_" not in json.dumps(rep) + text and f"{rep['verdict']}; what follows" in text
    for t, r in rep["reads"].items():
        say(f"   {t:32s}" + ", ".join(f"{g} {r[g]:+.3f}" for g in SC.GROUPS))
    r = rep["reads"]
    assert all(r[SC.FEATURES][g] - r[SC.T1][g] > SC.MARGIN for g in SC.RULE_GROUPS), "the world is not as meant"
    assert rep["verdict"] == "MTL kept (3 of 3 seeds); DGM not kept (0 of 3 seeds)", rep["verdict"]
    d = rep["described"]["code minus an untrained head's"]
    assert all(d[str(s)]["DGM"]["gain"] < 0 < d[str(s)]["MTL"]["gain"] for s in SC.SEEDS), d
    heads = [x for recs in rep["heads"].values() for x in recs]
    assert len(heads) == 33 and all(x["fit"] + x["held"] + x["unseen"] == 1019 for x in heads if "unseen" in x)
    kept = np.load(out / "keep" / "simclr_box_features.npz")["features"]
    assert kept.shape == (2, BOXES, 1019, 128) and len(torch.load(out / "keep" / "heads_s1.pt", weights_only=True)) == 5
    say(f"end to end, mixed world: {rep['verdict']} ({rep['seconds']} s); gate G2's largest difference {off:.1e}")


# --- the gates -------------------------------------------------------------------------------------------------------


def expect_stop(out, text, **kw):
    res = run(out, name="stop.json", **kw)
    rep = json.loads((out / "stop.json").read_text())
    assert res.returncode != 0 and text in rep.get("stopped", ""), (text, rep.get("stopped"), res.stderr[-1500:])
    assert "verdict" not in rep
    (out / "stop.json").unlink()
    say(f"stops: {rep['stopped'][:140]}")


def linked(out, name, like):
    (out / name).mkdir()
    for f in (out / like).iterdir():
        (out / name / f.name).symlink_to(f)
    return out / name


def test_gates(out):
    (out / "stopped.json").write_text(json.dumps({"stopped": "a stand-in failure"}))
    expect_stop(out, "stopped report", c252="stopped.json")
    shutil.copytree(out / "nets", out / "nets_other")
    w = torch.load(out / "nets_other" / "simclr.pt", weights_only=True)
    next(iter(w.values())).view(-1)[0] += 1
    torch.save(w, out / "nets_other" / "simclr.pt")
    expect_stop(out, "G4: simclr's weights differ", nets="nets_other")

    order = linked(out, "bank1_order", "bank1")
    ids = np.load(out / "bank1" / "train_ids.npy", allow_pickle=True)
    ids[[0, 1]] = ids[[1, 0]]
    (order / "train_ids.npy").unlink()
    np.save(order / "train_ids.npy", ids, allow_pickle=True)
    expect_stop(out, "G3: the 1 mm and 2 mm banks do not hold the same people", bank1="bank1_order")
    moved = linked(out, "bank2_moved", "bank2")
    for sp in SPLITS:
        x = np.load(out / "bank2" / f"{sp}_flair.npy")
        (moved / f"{sp}_flair.npy").unlink()
        np.save(moved / f"{sp}_flair.npy", np.roll(x, 1, axis=2))
    expect_stop(out, "G3: alignment fails", bank2="bank2_moved")

    z = np.load(out / "work" / "inputs.npz")["z"]
    (out / "work_short").mkdir()
    np.savez(out / "work_short" / "inputs.npz", z=z[:-1])
    expect_stop(out, "G1: stage 156's people could not be rebuilt", work="work_short")
    for name, path in (("T1 components", ("R223a", "MTL")), ("own s1", ("D218", "DGM", "1"))):
        rep = json.loads((out / "stage235.json").read_text())
        at = rep["comparisons"][SC.DESIGN]
        for k in path:
            at = at[k]
        at["read"] += 0.003
        (out / "moved.json").write_text(json.dumps(rep))
        expect_stop(out, f"G2: {name} does not reproduce", c235="moved.json")
    rep = json.loads((out / "stage252.json").read_text())
    rep["reads"]["simclr 4mm averaged"]["MTL"] -= 0.003
    (out / "moved.json").write_text(json.dumps(rep))
    expect_stop(out, "G2: SimCLR features does not reproduce", c252="moved.json")

    rng = np.random.default_rng(5)
    mixed = {sp: rng.permutation(k) for sp, k in SPLITS.items()}  # FLAIR scans handed to other people, in both banks alike
    for b in ("bank1", "bank2"):
        folder = linked(out, f"{b}_mixed", b)
        for sp in SPLITS:
            x = np.load(out / b / f"{sp}_flair.npy")
            (folder / f"{sp}_flair.npy").unlink()
            np.save(folder / f"{sp}_flair.npy", x[mixed[sp]])
    expect_stop(out, "G5: a head of seed 42 matches held-back people only", bank1="bank1_mixed", bank2="bank2_mixed")
    (out / "work_noise").mkdir()
    vent, table = R.column_groups()["VENT"], z.copy()
    table[:, vent] = rng.standard_normal((len(z), len(vent)))
    np.savez(out / "work_noise" / "inputs.npz", z=table)
    published(out, "work_noise", "_noise")
    expect_stop(out, "G5: seed 42's code reads VENT's raw measures at", work="work_noise", c235="stage235_noise.json",
                c252="stage252_noise.json")
    say("gates G1 to G5: each stops the job with no verdict")


def main(argv):
    part, out = argv[0], Path(argv[1])
    if out.exists():
        raise SystemExit(f"{out} exists: give a new folder")
    if part == "basics":
        test_rule()
        test_loss()
        test_read_cross()
        test_heads()
    elif part == "mixed":
        test_mixed(out)
        test_gates(out)
        shutil.rmtree(out)
    else:
        raise SystemExit(__doc__)
    say(f"TEST256 {part} PASSES with " + ", ".join(f"{f} {N.sha256(HERE / f)[:12]}" for f in ("score256.py", "heads256.py")))


if __name__ == "__main__":
    main(sys.argv[1:])
