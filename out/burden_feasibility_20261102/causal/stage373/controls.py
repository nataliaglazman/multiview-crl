"""Known synthetic omissions, including an exact full-volume replacement by private noise."""
import json
import numpy as np

from score import relative_log, mean_fraction
from roster import S


def control(x, q, mode):
    # Seven independent shared Gaussian factors plus an eighth, scan-specific source.
    f = np.eye(8)[:7]
    if mode == "drop":
        f[-1] = 0.
    elif mode == "replace":
        f[-1] = np.eye(8)[-1]
    s = x @ f.T
    k = int(np.linalg.matrix_rank(f))
    # Center and scale the radial feature using its population mean and variance.
    h = np.column_stack([s, ((s*s).sum(1)-k)/np.sqrt(2*k)])
    j = np.empty((len(x), 8, 8))
    j[:, :7] = f
    j[:, 7] = 2 * s @ f / np.sqrt(2*k)
    h = h @ q.T
    r = np.linalg.norm(h, axis=1)
    u = h / r[:, None]
    du = (np.eye(8) - u[:, :, None] * u[:, None, :]) @ (q @ j) / r[:, None, None]
    sv = np.linalg.svd(du, compute_uv=False)[:, :7]
    return relative_log(sv**2)


def check():
    co = {m: [] for m in ("intact", "drop", "replace")}
    equivalence = []
    for seed in range(10):
        rng = np.random.default_rng(seed)
        q = np.linalg.qr(rng.normal(size=(8, 8)))[0]
        shared = rng.normal(size=(128, 7))
        x = np.concatenate([np.column_stack([shared, rng.normal(size=128)]) for _ in range(2)])
        logs = {m: control(x, q, m) for m in co}
        for m, y in logs.items():
            co[m].append(mean_fraction(y))
        swapped = x.copy()
        swapped[:, [6, 7]] = x[:, [7, 6]]
        gap = np.max(np.abs(logs["replace"] - control(swapped, q, "intact")))
        equivalence.append(float(gap))
    assert max(equivalence) < 1e-10
    assert max(co["drop"]) < 1e-10
    out = {m: dict(count=sum(t < .10 for t in y), minimum=min(y), maximum=max(y)) for m, y in co.items()}
    out["private_swap_identity_max_error"] = max(equivalence)
    (S / "controls.json").write_text(json.dumps(out, indent=2)+"\n")
    print(out)


if __name__ == "__main__":
    check()
