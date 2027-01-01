"""Part U2: codes in the new people for the networks that have none there yet (short, on the card).   py26.sh export_U2.py"""
import sys
from pathlib import Path

S = Path(__file__).resolve().parent
C, D = S.parents[1], S.parents[2]
sys.path.insert(0, str(C / "stage267"))
import warm  # noqa: E402

assert Path(warm.__file__).parent.name == "stage267"
sys.path[:0] = [str(C / f"stage{k}") for k in (277, 398, 302, 296, 414, 326)]
import numpy as np  # noqa: E402
import torch  # noqa: E402
import bundle277  # noqa: E402

HEAD, FRESH = "ssl_aeenc_scanonly_t104_causal_nofield_fixedpos_s302a{}_{}_nb{}_codebatch_predict0_c{}_20k_s{}", Path("/data/natalia/stage413_fresh")
NETS = {**{f"contrastive128 {s}": ("_quiet398", "alike413", 31, 128, s) for s in (6, 7, 8)}, "auto alike 6": ("_quiet398", "rebuild413", 31, 512, 6), "auto random 6": ("_quiet398", "rebuild413", 1999, 512, 6), "auto drawn 6": ("", "rebuild413", 31, 512, 6)}
SAVED = {"contrastive128 6": "r34_contrastive128_6", "auto alike 6": "r34_autoencoder512_turnedup_look-alikes_6", "auto random 6": "r34_autoencoder512_turnedup_random_6", "auto drawn 6": "r34_autoencoder512_asdrawn_look-alikes_6"}
out, device = {}, warm.pick_device()
for n, k in NETS.items():
    run = D / "runs" / HEAD.format(*k)
    if not (D / "logs" / f"{run.name}.log").read_text().strip().endswith("DONE"):
        raise SystemExit(f"{n} is not trained to its end")
    _, model, pool, _, _ = bundle277.load(run, device)
    state = torch.load(run / "model_20000.pt", map_location="cpu")
    model.load_state_dict(state["model"]), pool.load_state_dict(state["pool"])
    made = lambda root, split, many: np.stack(warm.features(model, warm.Bank(str(root), split, "t1_04", many), device, pool=pool)["code"]).astype(np.float32)
    bank = D / f"bank_causal_nofield_fixedpos_s302a{k[0]}"
    out[f"{n}|new"], out[f"{n}|train"] = made(FRESH / ("new" if k[0] else "old"), "test", 1000), made(bank, "train", 2000)
    if n in SAVED:
        with np.load(C / f"stage413/codes/{SAVED[n]}_course.npz") as h:
            was = h["test_20000"]
        gap = float(np.abs(made(bank, "test", 1000) - was).max() / was.std())
        print(n, "usual people's code against the saved one, largest gap in SD", gap, flush=True)
        if not gap < 1e-2:
            raise SystemExit("A CHECK FAILS: another network than the one that was read")
    if not all(np.isfinite(out[f"{n}|{q}"]).all() for q in ("new", "train")):
        raise SystemExit("A CHECK FAILS: not finite")
np.savez(S / "U2_export.npz", **out)
print("EXPORT DONE", flush=True)
