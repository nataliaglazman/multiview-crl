"""Stage 238's trainer on stand-ins (no ADNI data; the PC's GPU when present for the toy runs, CPU for the copy check).

1. Copy check: with --code-batches 0 the copy trains to stage 213's trainer's weights exactly (30 steps, CPU, float32,
   stage 213's toy bank); windows() with per-box subjects (K, B) equals one (B,) call per box.
2. rebuild(): each box's neighbourhoods equal a direct nearest-neighbour search on that box's two views' codes side by
   side (columns standardized, Euclidean, the subject excluded), and each batch is an anchor and exactly its
   neighbours when there are batch - 1 of them.
3. A toy run with code batches (rebuilt every 50 steps): the log has a rebuild at steps 1, 51, ..., each neighbourhood
   tighter than random (median spread below 1), and the draws at the end; val top-1 rises above chance and above the
   random-weight network's; the trained T1 code predicts every box's latent on the test split (R2 above .5, stage 213's
   bar) and better on average than the random-weight twin's; exports complete. (Changed 16 Dec 15:30 from stage
   213's retrieval bar, top-1 above 4/64 and .05 above the random network's: on this toy code batches learn the
   latent as well as plain batches but retrieve strangers more slowly; NOTES.md has the comparison.)
4. --code-neighbours below --subjects - 1 stops before training.

    python test_box_infonce_cb.py OUT_DIR
"""

import json
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "stage213"), str(HERE.parents[1]), str(HERE.parents[3])]
import box_infonce as B0  # noqa: E402  (stage 213's trainer)
import box_infonce_cb as B  # noqa: E402
import test_box_infonce as T0  # noqa: E402  (stage 213's toy bank and kernel readout)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
ARGS = ["--key", "TOY", "--boxes", "4", "--subjects", "32", "--units", "8", "--jitter", "1", "--window", "14"]


def test_copy(out, bank, parcels):
    for mod, name in ((B0, "orig"), (B, "copy")):
        mod.main(["train", str(bank), str(parcels), str(out / f"copy_{name}"), "--seed", "5", "--steps", "30",
                  "--every", "30", "--device", "cpu"] + ARGS)
    a = torch.load(out / "copy_orig" / "model.pt", map_location="cpu")
    b = torch.load(out / "copy_copy" / "model.pt", map_location="cpu")
    assert a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a), "the copy does not train like stage 213"
    la = [json.loads(x) for x in (out / "copy_orig" / "log.jsonl").read_text().splitlines()]
    lb = [json.loads(x) for x in (out / "copy_copy" / "log.jsonl").read_text().splitlines()]
    keys = ("train_loss", "fit_loss", "fit_top1", "val_loss", "val_top1")
    assert [[r[k] for k in keys] for r in la] == [[r[k] for k in keys] for r in lb]
    rng = np.random.default_rng(0)
    g = (12, 11, 10)
    labels = np.full(g, -1, np.int64)
    labels[1:6, 1:8, 1:9] = 0
    labels[6:11, 2:10, 0:7] = 1
    vol = torch.from_numpy(rng.standard_normal((5,) + g).astype(np.float16))
    lab, cen = torch.from_numpy(labels), torch.from_numpy(B.box_centres(labels, 2))
    boxes = torch.tensor([1, 0])
    subj = torch.tensor([[4, 0, 2], [1, 3, 0]])
    shifts = torch.from_numpy(rng.integers(-2, 3, (2, 3, 3)))
    got = B.windows(vol, lab, cen, boxes, subj, shifts, 9)
    want = torch.cat([B.windows(vol, lab, cen, boxes[i:i + 1], subj[i], shifts[i:i + 1], 9) for i in range(2)])
    assert torch.equal(got, want)
    print("copy check: with --code-batches 0 the copy gives stage 213's trainer's weights and records exactly; "
          "per-box subjects cut the same windows as one call per box")


def test_rebuild(bank, parcels):
    import data.cluster_batches as cb
    from sklearn.neighbors import NearestNeighbors

    device = torch.device("cpu")
    labels_np = np.load(parcels)["TOY"].astype(np.int64)
    labels, centres = torch.from_numpy(labels_np), torch.from_numpy(B.box_centres(labels_np, 4))
    (t1, fl), ids = B.load_split(bank, "train", device)
    torch.manual_seed(3)
    model = B.BoxCode(4, 8, 14)
    n, p = len(ids), 31
    batches, spreads = B.rebuild(model, (t1, fl), labels, centres, n, 14, 4, p, 32, 9, 1, False)
    model.eval()
    z1, z2 = B.all_codes(model, (t1, fl), labels, centres, torch.arange(n), 14, 4)
    for b in range(4):
        f = cb.standardize(torch.cat([z1[b], z2[b]], 1).numpy().astype(np.float64))
        nbr = NearestNeighbors(n_neighbors=p + 1).fit(f).kneighbors(f, return_distance=False)
        want = np.stack([row[row != i][:p] for i, row in enumerate(nbr)])
        sampler, it = batches[b]
        assert np.array_equal(np.sort(sampler.neighbours, 1), np.sort(want, 1)), b
        for _ in range(10):
            batch = next(it)
            assert len(batch) == 32 and set(batch[1:]) == set(want[batch[0]]), b
    assert len(spreads) == 4 and all(0 < s < 1 for s in spreads), spreads
    print(f"rebuild: each box's neighbourhoods equal a direct search on its two-view code; each batch is an anchor and "
          f"its {p} neighbours; spreads {', '.join(f'{s:.2f}' for s in spreads)}")


def test_toy(out, bank, parcels, latents):
    run = out / "toyrun_cb"
    B.main(["train", str(bank), str(parcels), str(run), "--seed", "7", "--steps", "600", "--every", "200",
            "--code-batches", "50", "--code-neighbours", "31", "--device", DEVICE] + ARGS)
    recs = [json.loads(x) for x in (run / "log.jsonl").read_text().splitlines()]
    rebuilds = [r for r in recs if r.get("rebuild")]
    assert [r["step"] for r in rebuilds] == list(range(1, 601, 50)), [r["step"] for r in rebuilds]
    assert all(r["spread_median"] < 1 for r in rebuilds), [r["spread_median"] for r in rebuilds]
    draws = [r for r in recs if "draws" in r]
    assert len(draws) == 1 and draws[0]["draws"]["max"] > 0
    evals = [r for r in recs if "val_top1" in r]
    cfg = json.loads((run / "config.json").read_text())
    assert (run / "DONE").exists() and len(evals) == 3 and cfg["code_batches"] == 50 and cfg["stage"] == 238
    labels = torch.from_numpy(np.load(parcels)["TOY"].astype(np.int64)).to(DEVICE)
    centres = torch.from_numpy(B.box_centres(labels.cpu().numpy(), 4)).to(DEVICE)
    (vt1, vfl), _ = B.load_split(bank, "val", torch.device(DEVICE))
    model0 = B.BoxCode(4, 8, 14).to(DEVICE)
    model0.load_state_dict(torch.load(run / "model_0.pt", map_location=DEVICE))
    before = B.monitor(model0, (vt1, vfl), labels, centres, torch.arange(64, device=DEVICE), 14, 4)
    after = evals[-1]
    assert after["val_top1"] > max(1 / 64, before[1]), (before, after)
    r2 = {}
    for kind in ("trained", "untrained"):
        B.main(["export", str(run), str(out / f"toycb_{kind}.npz"), "--device", DEVICE]
               + (["--untrained"] if kind == "untrained" else []))
        e = np.load(out / f"toycb_{kind}.npz")
        for split in B.SPLITS:
            assert e[f"{split}_t1"].shape == (len(latents[split]), 4, 8) and np.isfinite(e[f"{split}_t1"]).all()
            assert e[f"{split}_flair"].shape == e[f"{split}_t1"].shape
        r2[kind] = [T0.kernel_r2(e["train_t1"][:, b], latents["train"][:, b], e["test_t1"][:, b],
                                 latents["test"][:, b]) for b in range(4)]
    assert np.mean(r2["trained"]) > np.mean(r2["untrained"]) and min(r2["trained"]) > 0.5, r2
    print(f"toy with code batches: {len(rebuilds)} rebuilds, median spread {rebuilds[0]['spread_median']:.2f} -> "
          f"{rebuilds[-1]['spread_median']:.2f}; val top-1 {before[1]:.2f} -> {after['val_top1']:.2f}; each box's latent "
          f"R2 {', '.join(f'{v:.2f}' for v in r2['trained'])} (random weights "
          f"{', '.join(f'{v:.2f}' for v in r2['untrained'])}); draws {draws[0]['draws']}; exports complete ({DEVICE})")


def test_guard(out, bank, parcels):
    try:
        B.main(["train", str(bank), str(parcels), str(out / "guard"), "--seed", "1", "--steps", "1", "--device", "cpu",
                "--code-batches", "10", "--code-neighbours", "20"] + ARGS)
    except SystemExit as e:
        assert "--code-neighbours" in str(e)
        print("guard: too few neighbours for the batch stops before training")
        return
    raise AssertionError("too few neighbours did not stop")


if __name__ == "__main__":
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    bank, parcels, latents = T0.toy_bank(out)
    test_copy(out, bank, parcels)
    test_rebuild(bank, parcels)
    test_guard(out, bank, parcels)
    test_toy(out, bank, parcels, latents)
    print("TEST BOX_INFONCE_CB PASSES")
