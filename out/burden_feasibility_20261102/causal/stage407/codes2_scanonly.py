"""Stage 407, second round: codes of scan-only networks of the main bank, loaded as part 1b loads them (warm.load_ae_run, stage 267), in check407.codes' format.
    python codes2_scanonly.py OUT RUN [RUN ...] [--device cuda]"""
import sys, time
from pathlib import Path
import numpy as np
S = Path(__file__).resolve().parent; sys.path.insert(0, str(S)); import check407 as K
D = K.D; sys.path[:0] = [str(D / "causal/stage267"), str(D.parents[1] / "out/regional_pilot_20261028/shim")]
import torch, warm
assert "stage267" in warm.__file__
argv = sys.argv[1:]; dev = "cuda"
if "--device" in argv: i = argv.index("--device"); dev = argv[i + 1]; del argv[i : i + 2]
out, runs, dev = Path(argv[0]), argv[1:], torch.device(dev); bank = D / "bank_causal_nofield_fixedpos"; nets = []; t = time.time()
for r in runs:
    rep, model, pool, residual, step = warm.load_ae_run(Path(r), dev); assert not residual and step == 20000 and (D.parents[1] / rep["args"]["bank"]).resolve() == bank.resolve()
    nets.append((Path(r).name, (model.encoder.eval(), model.encoder_v1.eval()), pool.units))
kept = np.load(out / "kept.npy"); n, m = kept.shape; assert m == len(K.MOVES); C = [[[], []] for _ in nets]; R = [[[], []] for _ in nets]


@torch.inference_mode()
def encode(array, v, into, batch=64):
    for s in range(0, len(array), batch):
        x = torch.from_numpy(np.asarray(array[s : s + batch], dtype=np.float32)[:, None]).to(dev)
        for q, (_, two, units) in enumerate(nets): into[q][v].append(two[v].net(x)[:, :units].cpu().numpy())


for v, key in enumerate(K.KEYS):
    encode(np.load(out / f"{key}.npy", mmap_mode="r").reshape(-1, 64, 64, 64), v, C); encode(np.load(bank / f"test_{key}.npy", mmap_mode="r"), v, R)
(out / "codes").mkdir(exist_ok=True)
for q, (name, _, units) in enumerate(nets): np.savez(out / "codes" / f"{name}.npz", changed=np.stack([np.concatenate(C[q][v]) for v in (0, 1)]).reshape(2, n, m, 2, -1), test=np.stack([np.concatenate(R[q][v]) for v in (0, 1)]))
print(f"{len(nets)} networks, {time.time() - t:.0f} s")
