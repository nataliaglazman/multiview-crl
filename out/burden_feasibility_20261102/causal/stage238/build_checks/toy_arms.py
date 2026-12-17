import json, sys
from pathlib import Path
import numpy as np
C = Path("/home/ng24/projects/multiview-crl/out/burden_feasibility_20261102/causal")
sys.path[:0] = [str(C / "stage238"), str(C / "stage213"), str(C.parent), "/home/ng24/projects/multiview-crl"]
import box_infonce_cb as B
import test_box_infonce as T0
out = Path(sys.argv[1]) / "arms"
out.mkdir(parents=True, exist_ok=True)
bank, parcels, lat = T0.toy_bank(out)
base = ["--key", "TOY", "--boxes", "4", "--subjects", "32", "--units", "8", "--jitter", "1", "--window", "14", "--device", "cuda"]
for steps in (600, 3000):
    for arm, extra in (("plain", []), ("cb", ["--code-batches", str(steps // 12), "--code-neighbours", "31"])):
        run = out / f"{arm}_{steps}"
        B.main(["train", str(bank), str(parcels), str(run), "--seed", "7", "--steps", str(steps), "--every", str(steps)] + base + extra)
        B.main(["export", str(run), str(out / f"{arm}_{steps}.npz"), "--device", "cuda"])
        e = np.load(out / f"{arm}_{steps}.npz")
        r2 = [T0.kernel_r2(e["train_t1"][:, b], lat["train"][:, b], e["test_t1"][:, b], lat["test"][:, b]) for b in range(4)]
        rec = [json.loads(x) for x in (run / "log.jsonl").read_text().splitlines()]
        ev = [r for r in rec if "val_top1" in r][-1]
        sp = [r["spread_median"] for r in rec if r.get("rebuild")]
        print(f"ARM {arm:5s} {steps:5d} steps: val top-1 {ev['val_top1']:.3f} fit top-1 {ev['fit_top1']:.3f}; latent R2 "
              f"{', '.join(f'{v:.2f}' for v in r2)}; spreads {[round(s, 2) for s in sp[:2]]}..{[round(s, 2) for s in sp[-1:]]}", flush=True)
