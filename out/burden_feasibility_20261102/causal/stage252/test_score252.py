"""Stage 252's scorer on stand-ins: no ADNI data and no downloaded weights (every stand-in network has random weights).

1. Helpers: the rule at its thresholds; `components` is stage 156's pcs; `cells` against a plain count; the window on
   the real box map; `prepared` against each toolkit's formula.
2. Places: on the real 1 mm grid with the real 256 boxes, a change inside one box moves that box's features most, in
   every network and level. (The box's 1 mm voxels come from stage 243's to_1mm, not from the scorer's window.)
3. End to end, run as a script, at ADNI's 1,019 subjects, on stand-in banks cut by adni_bank.py's own functions. Both
   worlds hold faint own-part patterns that the 2 mm T1 shows:
     plain     nothing else. "anatomix" hands the scan through unchanged: it reads what the bar reads, beats its
               random twin and does not pass;
     planted   a one-voxel checkerboard in one box, its strength following the DGM own parts (2 mm means cancel it).
               "mae" sees it and its twin cannot: it passes on DGM only. "simclr" cannot see it: it holds no more than T1
               and does not pass. "anatomix" and its twin both see it: above the bar, not above the twin, no pass.
4. Gates G1 to G5 each stop the job (on the planted world).
`networks` runs check 2 on an exported folder of real weights, after gate G4's own check, and reports what float16 loses
and the seconds per scan.

    python test_score252.py basics|planted|plain OUT_DIR       (checks 1-2; 3 and 4; 3)
    python test_score252.py networks NETS_DIR
Each part's last line names it and the checksums of the code it ran; submit_s252.sh wants all four for its own files.
"""

import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
D, C = HERE.parents[1], HERE.parent
sys.path[:0] = [str(HERE)] + [str(C / f"stage{s}") for s in (243, 235, 225, 223, 221, 218, 214, 213, 212, 190, 179, 156,
                                                             90)] + [
    str(D), str(D.parent / "regional_pilot_20261028" / "shim"), str(D.parents[1])]
import adni_bank as B  # noqa: E402
import core235 as K  # noqa: E402
import crop_gate as G  # noqa: E402
import nets252 as N  # noqa: E402
import region_adni as R  # noqa: E402
import score190 as S90  # noqa: E402
import score212 as SC2  # noqa: E402
import score223 as SC3  # noqa: E402
import score235 as S35  # noqa: E402
import score243 as S43  # noqa: E402
import score252 as SC  # noqa: E402
import test_score190 as T90  # noqa: E402
import torch  # noqa: E402

T0 = time.time()
JOBS = int(os.environ.get("JOBS", 4))
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
PARCELS = C / "stage212" / "run" / "parcels212.npz"
GRID, RES1, RES2, BOXES = (61, 69, 61), 64, 32, 4
SPLITS = {"train": 815, "val": 102, "test": 102}  # ADNI's 1,019 subjects
T90.GRID, T90.RES1, T90.RES2, T90.SPLITS = GRID, RES1, RES2, SPLITS
ENV = dict(os.environ, PYTHONPATH=os.pathsep.join(p for p in sys.path if p), OMP_NUM_THREADS="1",
           MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")


def say(text):
    print(f"[{time.time() - T0:5.0f} s] {text}", flush=True)


# --- 1. helpers ------------------------------------------------------------------------------------------------------


def calls(gain=0.05, low=0.001):
    return {"gain": gain, "interval": [low, 2 * gain]}


def test_helpers():
    good, none = {"bar": calls(), "twin": calls()}, {"bar": calls(0.0, -0.02), "twin": calls(0.0, -0.02)}
    assert SC.better(good)
    for k in ("bar", "twin"):
        assert not SC.better({**good, k: calls(0.0499)}) and not SC.better({**good, k: calls(0.08, 0.0)})
    comp = {net: {g: none for g in SC.GROUPS} for net in SC.TWIN}
    assert SC.words(SC.verdict(comp)) == "none" and SC.follows(SC.verdict(comp)).startswith("no reason")
    comp["mae"] = {"VENT": good, "MTL": none, "DGM": good}
    comp["simclr"] = {"VENT": good, "MTL": none, "DGM": none}
    assert SC.verdict(comp) == {"mae": ["DGM"]} and SC.words(SC.verdict(comp)) == "mae reads DGM better"
    assert "from mae is worth proposing" in SC.follows(SC.verdict(comp)) and SC.verdict(comp, 0.06) == {}

    rng = np.random.default_rng(0)
    tr, rows = rng.standard_normal((90, 300)).astype(np.float16), rng.standard_normal((50, 300)).astype(np.float16)
    f, kept = SC.components(tr, rows)
    assert np.array_equal(f, R.pcs(tr, rows)) and 0.64 < kept < 1, kept
    assert np.array_equal(SC.components(tr[:, :64], rows[:, :64])[0], rows[:, :64].astype(np.float64))

    lab = rng.integers(-1, 5, (8, 12, 8))
    for side in (1, 2, 4):
        got = SC.cells(lab, side, 5).reshape([s // side for s in lab.shape])
        for at in np.ndindex(got.shape):
            v = lab[tuple(slice(side * i, side * i + side) for i in at)]
            count = [(v == b).sum() for b in range(5)]
            assert got[at] == (int(np.argmax(count)) if sum(count) else -1), (side, at)

    T90.test_geometry()
    p = np.load(PARCELS)
    win = SC.Window(p[SC.SET], p["domain"].astype(bool), (-1, 0, -1), 192, N.STEP, N.SIDES)
    assert win.size1.tolist() == [160, 192, 160] and win.start1.tolist() == [17, 0, 5], (win.start1, win.size1)
    assert {k: len(v) for k, v in win.kept.items()}["2mm"] == int(p["domain"].sum())
    try:
        SC.Window(p[SC.SET], p["domain"].astype(bool), (-1, 0, -1), 160, N.STEP, N.SIDES)
        raise AssertionError("a window outside the bank was accepted")
    except ValueError:
        pass

    x = np.zeros((9, 8, 7), np.float16)
    x[2:7, 1:6, 2:6] = rng.standard_normal((5, 5, 4))
    x[2, 1, 2] = 0  # outside the brain, inside its box
    a, r, v = N.prepared(x, "anatomix"), N.prepared(x, "resenc"), np.where(x != 0, x, x[x != 0].min()).astype(np.float32)
    assert a.min() == 0 and a.max() == 1 and (a[x == 0] == 0).all() and np.allclose(a, (v - v.min()) / np.ptp(v))
    box = v[2:7, 1:6, 2:6]
    assert np.allclose(r[2:7, 1:6, 2:6], (box - box.mean()) / box.std(), atol=1e-5) and r.shape == x.shape
    assert np.allclose(r[0, 0, 0], (v.min() - box.mean()) / box.std(), atol=1e-5)
    say("helpers: the rule's thresholds; components = pcs; cells = a plain count; the window is 160 x 192 x 160 mm from "
        "(17, 0, 5); each input as its toolkit scales it")


# --- stand-in networks -----------------------------------------------------------------------------------------------


def seeded(name, seed):
    torch.manual_seed(seed)
    return N.build(name)


def blind(net):
    """The same ResEnc, its first convolution a blur that cancels a one-voxel checkerboard exactly."""
    k = torch.tensor([1.0, 2.0, 1.0]) / 4
    conv = net.stem["convs"][0].conv
    with torch.no_grad():
        conv.weight.copy_(torch.randn(len(conv.weight), 1, 1, 1, 1) * torch.einsum("i,j,k->ijk", k, k, k))
    return net


def with_stored_statistics(net, scans):
    """anatomix's stand-in: its batch norms' stored statistics, averaged over some prepared windows."""
    norms = [m for m in net.modules() if isinstance(m, torch.nn.BatchNorm3d)]
    for m in norms:
        m.momentum = None  # a plain average
    net.to(DEVICE).train()
    with torch.no_grad():
        for x in scans:
            net(torch.from_numpy(x).to(DEVICE).permute(2, 1, 0)[None, None])
    return net.eval()


def passes_through(net):
    """anatomix's U-Net set to hand the scan on unchanged in all 16 channels: its outermost skip path (layers 0, 3, 6,
    then 59, 62, 65) copies, and nothing else reaches the output. Stored statistics 0 and 1: its norms copy too."""
    with torch.no_grad():
        for i in (0, 3, 6, 59, 62, 65):
            w = net.model[i].weight
            w.zero_()
            for c in range(len(w)):
                w[c, c if w.shape[1] > 1 else 0, 1, 1, 1] = 1
    return net


def export(folder, nets):
    """The five networks as nets252.py's export writes them: weights, and parity252.json with their fingerprints."""
    folder.mkdir(parents=True, exist_ok=True)
    rep = {"torch": torch.__version__, "anatomix_network_sha256": N.sha256(HERE / "anatomix_network.py"), "networks": {}}
    for name, net in nets.items():
        torch.save({k: v.cpu() for k, v in net.state_dict().items()}, folder / f"{name}.pt")
        rep["networks"][name] = {"sha256": N.sha256(folder / f"{name}.pt"),
                                 "fingerprint": N.fingerprint(N.load(folder, name, DEVICE), N.KIND[name], DEVICE)}
    (folder / "parity252.json").write_text(json.dumps(rep))
    return folder


def stand_ins(anatomix):
    """mae sees the checkerboard; simclr and the ResEnc twin do not."""
    return {"anatomix": anatomix, "anatomix_twin": seeded("anatomix_twin", 0),
            "mae": seeded("mae", 1), "simclr": blind(seeded("simclr", 2)), "resenc_twin": blind(seeded("resenc_twin", 0))}


# --- 2. places -------------------------------------------------------------------------------------------------------


def smooth(rng, shape, sigma):
    from scipy import ndimage

    v = ndimage.gaussian_filter(rng.standard_normal(shape).astype(np.float32), sigma)
    return v / v.std()


def test_places(folder, names=SC.ORDER, boxes=(214, 121, 28, 3, 77, 190)):
    """A change inside one real box moves that box's features most, in every network and level of `folder`."""
    p = np.load(PARCELS)
    labels, domain = p[SC.SET], p["domain"].astype(bool)
    win = SC.Window(labels, domain, (-1, 0, -1), 192, N.STEP, N.SIDES)
    fine = S43.to_1mm(np.where(domain, labels, -1), (-1, 0, -1), -1)
    rng = np.random.default_rng(252)
    base = np.where(fine >= 0, smooth(rng, fine.shape, 1.5), 0).astype(np.float32)
    bump, lo, hi = smooth(rng, fine.shape, 1.5), base.min(), base.max()
    cut = tuple(slice(int(s), int(s + z)) for s, z in zip(win.start1, win.size1))
    k = int(labels.max()) + 1
    for name in names:
        kind, net = N.KIND[name], N.load(folder, name, DEVICE)

        def features(scan):
            x = torch.from_numpy(N.prepared(scan, kind)[cut].copy()).to(DEVICE)
            return {level: m.flatten(1)[:, torch.from_numpy(win.kept[level]).to(DEVICE)].float().cpu().numpy()
                    for level, m in N.maps(net, kind, x).items()}

        before, t = features(base), time.time()
        lead = {level: [] for level in before}
        for b in boxes:
            scan = np.where(fine == b, np.clip(base + 0.7 * bump, lo, hi), base).astype(np.float32)
            for level, f in features(scan).items():
                moved = (((f - before[level]) / before[level].std(1, keepdims=True)) ** 2).mean(0)
                per = np.bincount(win.box[level], moved, k) / np.bincount(win.box[level], minlength=k)
                top, second = np.argsort(per)[::-1][:2]
                assert top == b, f"{name} {level}: a change in box {b} moves box {top} most"
                lead[level].append(per[top] / per[second])
        lost = {level: float((((f.astype(np.float16) - f) ** 2).mean(1) / f.var(1)).max()) for level, f in before.items()}
        assert max(lost.values()) < 1e-4, (name, lost)
        say(f"places, {name}: the changed box moves most in every case; it leads the next box "
            + ", ".join(f"{min(v):.1f}- to {max(v):.1f}-fold at {level}" for level, v in lead.items())
            + f"; float16 loses at most {max(lost.values()):.1e} of a channel's variance; "
              f"{(time.time() - t) / len(boxes):.2f} s a scan")


# --- 3. the stand-in worlds ------------------------------------------------------------------------------------------


def on_input_grid(labels2):
    """A 2 mm label map on the input grid: input voxel x lies in 2 mm voxel (x - bank_start) // 2."""
    at = [(np.arange(n) - S90.bank_start(n, 2, RES2)) // 2 for n in GRID]
    ok = np.ix_(*[(i >= 0) & (i < RES2) for i in at])
    out = np.full(GRID, -1)
    out[ok] = labels2[np.ix_(*[i[(i >= 0) & (i < RES2)] for i in at])]
    return out


def noisy(rng, u, share):
    """Standardized columns of u, each mixed with noise so that it keeps `share` of the variance."""
    return np.sqrt(share) * (u - u.mean(0)) / u.std(0) + np.sqrt(1 - share) * rng.standard_normal(u.shape)


def own_parts(z):
    """The read groups' own parts by stage 235's fast path (the scorer's gate G1 checks it against stage 156's)."""
    groups, splits, out = R.column_groups(), K.outer_splits(len(z)), np.zeros(z.shape)
    for g in SC.GROUPS:
        others = [j for j in range(z.shape[1]) if j not in groups[g]]
        out[:, groups[g]] = K.base_oof(z[:, others], z[:, groups[g]], splits)
    return out


def build(out, planted):
    """Both banks, stage 156's table, the boxes and a stage 235 report for one world. The scans: a ball with a fixed
    template, waves that follow six latents (as the table's measures do), voxel noise, faint blobs that follow the MTL
    and DGM own parts in two boxes; with `planted`, a one-voxel checkerboard in the most central box of the T1 scans,
    cut into eight slabs whose strengths follow the DGM own parts."""
    rng = np.random.default_rng(252)
    n, groups = sum(SPLITS.values()), R.column_groups()
    ids = [f"stand{i:04d}" for i in range(n)]
    latent = rng.standard_normal((n, 6))
    k = sum(len(c) for c in groups.values())
    z = G.standardized(latent @ rng.standard_normal((6, k)) + 0.7 * rng.standard_normal((n, k)))
    own = own_parts(z)

    c = (np.indices(GRID, np.float32) - (np.array(GRID, np.float32)[:, None, None, None] - 1) / 2) / 27.5
    ball = (c ** 2).sum(0) < 0.8 ** 2
    whole, brain2 = (B.centre_box(v, RES2) for v in B.block_mean(ball.astype(np.float32), np.ones(GRID, bool), 2))
    domain = B.centre_box(B.block_mean(ball.astype(np.float32), ball, 2)[1], RES2).astype(bool)
    labels = R.geometric(domain, BOXES)
    middle = np.argwhere(domain).mean(0)
    near = sorted(range(BOXES), key=lambda b: np.linalg.norm(np.argwhere(labels == b).mean(0) - middle))
    fine = on_input_grid(labels)

    blobs = []
    for g, b in zip(("MTL", "DGM"), near[-2:]):
        spots = np.argwhere((fine == b) & ball)
        for s in spots[rng.choice(len(spots), len(groups[g]), replace=False)]:
            blobs.append(np.exp(-((np.indices(GRID, np.float32) - s[:, None, None, None]) ** 2).sum(0) / (2 * 2.5 ** 2)))
    faint = 0.2 * np.column_stack([noisy(rng, own[:, groups[g]], 0.25) for g in ("MTL", "DGM")])
    inside = (fine == near[0]) & (on_input_grid(np.where(whole > 0.999, 1, 0)) == 1)  # whole 2 mm cells of tissue
    cuts = np.quantile(np.argwhere(inside)[:, 0], np.linspace(0, 1, 9))
    x0 = np.indices(GRID)[0]
    slabs = [inside & (x0 >= lo) & (x0 < hi if j < 7 else x0 <= hi) for j, (lo, hi) in enumerate(zip(cuts, cuts[1:]))]
    checker = (-1.0) ** np.indices(GRID).sum(0) * np.stack(slabs)
    strength = np.clip(2 + 0.6 * noisy(rng, own[:, groups["DGM"]], 0.6), 0, None)

    waves = np.stack([np.cos(np.pi * (j + 1) * c[j % 3] + j) for j in range(6)])
    parts = np.concatenate([waves, np.stack(blobs), checker]).astype(np.float32)
    banks = {v: {1: np.empty((n, *(RES1,) * 3), np.float16), 2: np.empty((n, *(RES2,) * 3), np.float16)}
             for v in ("t1", "flair")}
    for view, seed in (("t1", 1), ("flair", 2)):
        r = np.random.default_rng(seed)
        mix, template = r.standard_normal((6, 6)), 3 + 3 * smooth(r, GRID, 5)
        for i in range(n):
            w = np.concatenate([0.4 * latent[i] @ mix, faint[i], strength[i] * (planted and view == "t1")])
            x = template + np.tensordot(w.astype(np.float32), parts, 1) + 0.3 * r.standard_normal(GRID, np.float32)
            for side, res in ((1, RES1), (2, RES2)):
                banks[view][side][i] = T90.bank_scans((x * ball)[None], ball, side, res)[0]
    for side, res in ((1, RES1), (2, RES2)):
        T90.write_bank(out / f"bank{side}", ids, {v: banks[v][side] for v in banks}, side, res)
    (out / "work").mkdir(exist_ok=True)
    np.savez(out / "work" / "inputs.npz", z=z)
    np.savez_compressed(out / "parcels212.npz", **{SC.SET: labels, "domain": domain})
    published(out, "stage235_score.json", out / "work")

    win = SC.Window(labels, domain, S90.grid_offsets(out / "bank1", out / "bank2"), RES1, N.STEP, N.SIDES)
    one = banks["t1"][1][0][tuple(slice(int(s), int(s + z)) for s, z in zip(win.start1, win.size1))].astype(np.float32)
    two = banks["t1"][2][0][tuple(slice(int(s), int(s + z)) for s, z in zip(win.start, win.size))].astype(np.float32)
    means = one.reshape(*np.ravel([(s, 2) for s in win.size])).mean((1, 3, 5))
    solid = (one != 0).reshape(*np.ravel([(s, 2) for s in win.size])).all((1, 3, 5))
    same = np.corrcoef(means[solid], two[solid])[0, 1]
    assert same > 0.999, f"the 1 mm window's block means are not the 2 mm window (r {same:.4f})"
    return win


def published(out, name, work):
    """A stand-in stage 235 report: the boxes' corrected T1 reads by stage 235's own functions."""
    from joblib import Parallel, delayed

    z, _, _, _ = R.load_work(work)
    groups = R.column_groups()
    lay = S35.Layout(z, own_parts(z), groups, K.outer_splits(len(z)))
    p = np.load(out / "parcels212.npz")
    named, domain = SC2.parcel_names(SC.SET, p[SC.SET]), p["domain"]
    dom, flat = SC3.masked_voxels(out / "bank2", domain, "t1"), p[SC.SET][domain]
    rows = np.concatenate([dom[s] for s in SPLITS])
    got = Parallel(n_jobs=JOBS)(delayed(K.corrected_reads)(R.pcs(dom["train"][:, flat == v], rows[:, flat == v]), lay.honest,
                                                           lay.u, lay.splits) for v in named.values())
    res = {c: {SC.DESIGN: r} for c, r in zip(named, got)}
    reads = {g: {"read": S35.family(lay, list(named), res, SC.DESIGN, g)[0]} for g in SC.GROUPS}
    (out / name).write_text(json.dumps({"stage": 235, "comparisons": {SC.DESIGN: {"R223a": reads}}}))
    return reads


def run(out, name="score.json", bank1="bank1", bank2="bank2", work="work", c235="stage235_score.json", nets="nets"):
    argv = [sys.executable, str(HERE / "score252.py"), str(out / name), "--bank", str(out / bank2), "--bank1",
            str(out / bank1), "--work", str(out / work), "--parcels", str(out / "parcels212.npz"), "--cached235",
            str(out / c235), "--nets", str(out / nets), "--jobs", str(JOBS), "--subjects-from-bank"]
    return subprocess.run(argv, env=ENV, capture_output=True, text=True)


def finished(out, tag):
    res = run(out)
    assert res.returncode == 0, res.stdout[-3000:] + res.stderr[-3000:]
    rules = subprocess.run([sys.executable, str(HERE / "score252.py"), "rules", str(out / "score.json"), "--summary",
                            str(out / "rules.txt")], env=ENV, capture_output=True, text=True)
    assert rules.returncode == 0, rules.stderr[-3000:]
    rep, text = json.loads((out / "score.json").read_text()), (out / "rules.txt").read_text()
    assert "stopped" not in rep, rep.get("stopped")
    assert rep["offsets"] == [-1, 0, -1] and rep["subjects"] == 1019 and rep["margin"] == SC.MARGIN
    assert max(abs(x - y) for x, y in rep["read_check"].values()) < 1e-9, rep["read_check"]
    assert min(rep["vent_raw"].values()) >= SC.VENT_RAW, rep["vent_raw"]
    for net, twin in SC.TWIN.items():
        for g in SC.GROUPS:
            c = rep["comparisons"][net][g]
            for key, other in (("bar", SC.BAR), ("twin", twin)):
                assert abs(c[key]["gain"] - (rep["reads"][net][g] - rep["reads"][other][g])) < 1e-12
    assert rep["verdict"] == SC.words(SC.verdict(rep["comparisons"])) and f"{rep['verdict']}; what follows" in text
    assert sum(rep["picks"]["mae"]["DGM"].values()) == 5 and "_S_" not in json.dumps(rep) + text
    for s in (SC.BAR, *SC.ORDER):
        say(f"   {tag}, {s}: " + ", ".join(f"{g} {rep['reads'][s][g]:+.3f}" for g in SC.GROUPS)
            + (f"; raw VENT {rep['vent_raw'][s]:.2f}" if s in rep["vent_raw"] else ""))
    return rep


def test_end_to_end(out, planted):
    tag = "planted" if planted else "plain"
    out.mkdir(parents=True)
    win = build(out, planted)
    net = seeded("anatomix", 0)  # its twin's weights
    if planted:
        net = with_stored_statistics(net, list(SC.windows(out / "bank1" / "val_t1.npy", "anatomix", win.start1,
                                                          win.size1))[:40])
    export(out / "nets", stand_ins(net if planted else passes_through(net)))
    say(f"{tag} world built: window {win.size1.tolist()} mm from {win.start1.tolist()}, its block means are the 2 mm "
        f"bank's window")
    rep = finished(out, tag)
    c = rep["comparisons"]
    if planted:
        assert rep["verdict"] == "mae reads DGM better", (rep["verdict"], rep["reads"])
        assert c["simclr"]["DGM"]["bar"]["gain"] < SC.MARGIN, c["simclr"]["DGM"]
        assert c["anatomix"]["DGM"]["bar"]["gain"] >= SC.MARGIN > c["anatomix"]["DGM"]["twin"]["gain"], c["anatomix"]["DGM"]
    else:
        assert rep["verdict"] == "none" and rep["follows"].startswith("no reason"), (rep["verdict"], rep["reads"])
        for g in SC.RULE_GROUPS:
            x = c["anatomix"][g]
            assert abs(x["bar"]["gain"]) < 0.02 and x["twin"]["gain"] >= SC.MARGIN and x["twin"]["interval"][0] > 0, (g, x)
    say(f"end to end, {tag} world: {rep['verdict']} ({rep['seconds']} s)")


# --- 4. the gates ----------------------------------------------------------------------------------------------------


def expect_stop(out, words, **kw):
    res = run(out, name="stop.json", **kw)
    rep = json.loads((out / "stop.json").read_text())
    assert res.returncode != 0 and words in rep.get("stopped", ""), (words, rep.get("stopped"), res.stderr[-1500:])
    assert "verdict" not in rep
    (out / "stop.json").unlink()
    say(f"stops: {rep['stopped'][:130]}")


def test_gates(out):
    (out / "stopped.json").write_text(json.dumps({"stopped": "a stand-in failure"}))
    expect_stop(out, "stopped report", c235="stopped.json")

    parity = json.loads((out / "nets" / "parity252.json").read_text())

    def nets(name, change):
        shutil.copytree(out / "nets", out / name)
        p = json.loads(json.dumps(parity))
        change(p, out / name)
        (out / name / "parity252.json").write_text(json.dumps(p))
        return name

    def other_weights(p, folder):
        w = torch.load(folder / "simclr.pt", weights_only=True)
        next(iter(w.values())).view(-1)[0] += 1
        torch.save(w, folder / "simclr.pt")

    def other_features(p, folder):
        f = p["networks"]["mae"]["fingerprint"]["8mm"]
        f["sample"][7] += 0.01 * f["sd"]

    def other_code(p, folder):
        p["anatomix_network_sha256"] = "0" * 64

    def overflowing(p, folder):
        net = N.load(folder, "anatomix", "cpu")
        last = [m for m in net.modules() if isinstance(m, torch.nn.Conv3d)][-1]
        last.weight.mul_(1e9)
        p["networks"]["anatomix"] = json.loads((export(folder / "one", {"anatomix": net}) / "parity252.json").read_text())[
            "networks"]["anatomix"]
        shutil.move(folder / "one" / "anatomix.pt", folder / "anatomix.pt")

    expect_stop(out, "G4: simclr's weights differ", nets=nets("nets_weights", other_weights))
    expect_stop(out, "G4: mae's features for the fixed volume differ", nets=nets("nets_features", other_features))
    expect_stop(out, "G4: anatomix_network.py differs", nets=nets("nets_code", other_code))

    (out / "bank1_order").mkdir()
    for f in (out / "bank1").iterdir():
        (out / "bank1_order" / f.name).symlink_to(f)
    ids = np.load(out / "bank1" / "train_ids.npy", allow_pickle=True)
    ids[[0, 1]] = ids[[1, 0]]
    (out / "bank1_order" / "train_ids.npy").unlink()
    np.save(out / "bank1_order" / "train_ids.npy", ids, allow_pickle=True)
    expect_stop(out, "G3: the 1 mm and 2 mm banks do not hold the same subjects", bank1="bank1_order")
    shutil.copytree(out / "bank2", out / "bank2_moved")
    for f in (out / "bank2_moved").glob("*_*.npy"):
        if "ids" not in f.name:
            np.save(f, np.roll(np.load(f), 1, axis=2))
    expect_stop(out, "G3: alignment fails", bank2="bank2_moved")

    z = np.load(out / "work" / "inputs.npz")["z"]
    for name, table in (("work_short", z[:-1]), ("work_noise", z.copy())):
        (out / name).mkdir()
        if name == "work_noise":
            vent = R.column_groups()["VENT"]
            table[:, vent] = np.random.default_rng(1).standard_normal((len(z), len(vent)))
        np.savez(out / name / "inputs.npz", z=table)
    expect_stop(out, "G1: stage 156's subjects could not be rebuilt", work="work_short")

    moved = json.loads((out / "stage235_score.json").read_text())
    moved["comparisons"][SC.DESIGN]["R223a"]["MTL"]["read"] += 0.003
    (out / "moved.json").write_text(json.dumps(moved))
    expect_stop(out, "G2: the bar does not reproduce stage 235's", c235="moved.json")
    expect_stop(out, "G5: anatomix gives numbers that are not finite", nets=nets("nets_overflow", overflowing))
    published(out, "noise_235.json", out / "work_noise")
    expect_stop(out, "G5: anatomix's best box reads VENT's raw measures at", work="work_noise", c235="noise_235.json")
    say("gates G1 to G5: each stops the job with no verdict")


def main(argv):
    part, out = argv[0], Path(argv[1])
    if part == "networks":
        parity = json.loads((out / "parity252.json").read_text())
        for name in SC.ORDER:
            wrong, _ = N.check(out, name, parity, DEVICE)
            assert not wrong, wrong
        test_places(out)
    else:
        if out.exists():
            raise SystemExit(f"{out} exists: give a new folder")
        if part == "basics":
            test_helpers()
            test_places(export(out, stand_ins(seeded("anatomix", 3))))
        elif part in ("planted", "plain"):
            test_end_to_end(out, part == "planted")
            if part == "planted":
                test_gates(out)
        else:
            raise SystemExit(__doc__)
        shutil.rmtree(out)
    code = ", ".join(f"{f} {N.sha256(HERE / f)[:12]}" for f in ("score252.py", "nets252.py"))
    say(f"TEST252 {part} PASSES with {code}"
        + (f" on parity252.json {N.sha256(out / 'parity252.json')[:12]}" if part == "networks" else ""))


if __name__ == "__main__":
    main(sys.argv[1:] if len(sys.argv) == 3 else ["help", "help"])
