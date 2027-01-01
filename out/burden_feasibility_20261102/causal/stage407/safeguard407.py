"""Stage 407, "Change to the first check": codes of people 0-149 from remade residuals against codes from the stored ones, and against warm.features. CPU."""
import sys
from pathlib import Path
S = Path(__file__).resolve().parent; sys.path.insert(0, str(S))
import numpy as np, torch, check407 as K, code_audit, warm
bank = str(K.D / "bank_causal_nofield_fixedpos"); R = K.Residual(bank); n = 150
remade = {k: np.stack([R(np.load(f"{bank}/test_{k}.npy", mmap_mode="r")[i], k) for i in range(n)]) for k in K.KEYS}
torch.set_num_threads(4); dev = torch.device("cpu"); first = True
for run in sys.argv[1:]:
    report, model, pool, residual, step = code_audit.load_run(Path(run), dev); assert residual
    saved = np.load(S / "practice/codes" / f"{Path(run).name}.npz")["test"]; got = [[], []]
    with torch.inference_mode():
        for s in range(0, n, 25):
            x = torch.from_numpy(np.concatenate([np.stack([np.load(f"{bank}/test_{k}.npy", mmap_mode="r")[s : s + 25].astype(np.float32), remade[k][s : s + 25].astype(np.float32)], 1) for k in K.KEYS]))
            z = torch.cat([pool.head(p) for p in pool.pooled(model._encode(x, 2, None))])[:, : pool.units].numpy().reshape(2, 25, -1)
            for v in (0, 1): got[v].append(z[v])
    new = np.stack([np.concatenate(g) for g in got]); off = np.sqrt(((new - saved[:, :n]) ** 2).mean(1)) / saved.std(1)
    print(f"remade against stored residual: worst unit off by {off.max():.2e} of the spread ({'OK' if off.max() <= 0.01 else 'MISSES 1%'})", flush=True)
    if first:
        f = np.stack(warm.features(model, warm.Bank(bank, "test", K.KEYS[0], residual=True), dev, pool=pool)["code"]); d = np.sqrt(((f - saved) ** 2).mean(1)) / saved.std(1); print(f"warm.features against check407's codes, 1,000 people: {d.max():.2e} of the spread", flush=True); first = False
