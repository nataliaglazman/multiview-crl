"""From stage 406's saved draws, after the result: bias left in each model's own codes minus at its 8 mm averages (above 0: 8 mm leaves less). Same drawing of people and pairs as read406.over_pairs."""
import json
from pathlib import Path
import numpy as np
H = Path(__file__).parent
d = np.load(H / "bias_draws.npz"); g = [str(x) for x in d["groups"]]
pick = np.random.default_rng([406, 6]).integers(0, 6, (1000, 6))
def v(x):
    s = x[pick, np.arange(1, 1001)[:, None]].mean(1); return [float(x[:, 0].mean()), *map(float, np.percentile(s, [2.5, 97.5]))]
out = {}
for key in ("bias", "usual"):
    for k in "ca":
        x = d[f"code_{k}_{key}"] - d[f"p8_{k}_{key}"]
        out[f"{k} {key}"] = {n: v(x[:, :, i]) for i, n in enumerate(g)} | {"copies": x[:, 0, 0].tolist()}
        print(k, key, "copies", x[:, 0, 0].round(3)); [print("   ", n, np.round(v(x[:, :, i]), 3)) for i, n in enumerate(g) if k == "c" or i == 0]
    x = (d[f"code_c_{key}"] - d[f"p8_c_{key}"]) - (d[f"code_a_{key}"] - d[f"p8_a_{key}"]); print("contrastive's drop minus autoencoder's", key, np.round(v(x[:, :, 0]), 3), x[:, 0, 0].round(3))
(H / "own_codes.json").write_text(json.dumps(out, indent=1))
