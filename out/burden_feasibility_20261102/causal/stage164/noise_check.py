"""What chance and sampling noise look like for stage 159's partial R2: 5 code directions, a base of about 81 columns."""
import numpy as np
rng = np.random.default_rng(0)

def partial_r2(y, L, base):
    q, _ = np.linalg.qr(base)
    ry = y - q @ (q.T @ y)
    rL = L - q @ (q.T @ L)
    b, *_ = np.linalg.lstsq(rL, ry, rcond=None)
    return 1 - ((ry - rL @ b) ** 2).sum() / (ry ** 2).sum()

def sims(n, p, true, extra=0, reps=2000):
    out, out2 = [], []
    for _ in range(reps):
        base = np.column_stack([np.ones(n), rng.standard_normal((n, p - 1))])
        L = rng.standard_normal((n, 5))
        # a link carried by the 5 directions with population partial R2 = true
        beta = rng.standard_normal(5); beta /= np.linalg.norm(beta)
        s = L @ beta
        y = np.sqrt(true) * s + np.sqrt(1 - true) * rng.standard_normal(n) if true > 0 else rng.standard_normal(n)
        out.append(partial_r2(y, L, base))
        if extra:
            z = rng.standard_normal((n, extra))   # columns unrelated to anything
            out2.append(partial_r2(y, L, np.column_stack([base, z])))
    out = np.array(out)
    r = dict(mean=out.mean(), p5=np.percentile(out, 5), p50=np.median(out), p95=np.percentile(out, 95), p99=np.percentile(out, 99))
    if extra:
        ratio = np.array(out2) / out
        r.update(ratio_p5=np.percentile(ratio, 5), ratio_p50=np.median(ratio), ratio_p95=np.percentile(ratio, 95),
                 below75=(ratio < .75).mean())
    return r

for n, lab in ((389, "plasma (NfL)"), (270, "CSF"), (472, "tau PET")):
    r = sims(n, 81, 0.0)
    print(f"no link, n {n} {lab}: mean {r['mean']:.3f}, median {r['p50']:.3f}, 95th {r['p95']:.3f}, 99th {r['p99']:.3f}")
r = sims(389, 81, 0.057, extra=80)
print(f"true .057, n 389: estimate 5th–95th {r['p5']:.3f}–{r['p95']:.3f} (median {r['p50']:.3f})")
print(f"  adding 80 unrelated columns: ratio 5th–95th {r['ratio_p5']:.2f}–{r['ratio_p95']:.2f}, median {r['ratio_p50']:.2f}; ratio < .75 in {r['below75']:.0%}")
r = sims(389, 81, 0.057, extra=30)
print(f"  adding 30 unrelated columns: ratio 5th–95th {r['ratio_p5']:.2f}–{r['ratio_p95']:.2f}, median {r['ratio_p50']:.2f}; ratio < .75 in {r['below75']:.0%}")
