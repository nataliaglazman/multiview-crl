"""Stage 411: the whole program on made-up products laid out as the saved ones. python try411.py FOLDER"""
import subprocess, sys
from pathlib import Path
import numpy as np
A = Path(sys.argv[1]); r = np.random.default_rng(0); n = 982; S = (42, 1, 2, 3, 4, 5)
for d in ("stage384/local", "stage400/local", "stage406/bias_run/local", "stage406/local", "stage408/local"): (A / d).mkdir(parents=True, exist_ok=True)
ids = np.array([f"made{i}" for i in range(1552)]); [np.save(A / s / "ids.npy", ids) for s in ("stage384", "stage400", "stage406")]
held = np.zeros(n, bool); held[-272:] = True
for d in ("stage384", "stage406"): np.savez(A / d / "local/people.npz", rows=np.arange(570, 1552), y=np.zeros((n, 2)), held=held, cov=np.zeros((n, 1)), at=np.arange(5), seed=1)
g, own = r.standard_normal((n, 10)), {k: r.standard_normal((n, 30)) for k in "cau"}
def put(f, z):
    out = {}
    for v in range(2):
        x = 3 * g @ r.standard_normal((10, 400)) / 3 + z @ r.standard_normal((30, 400)) / 5 + .5 * r.standard_normal((n, 400)); x = x - x.mean(0); out[f"all_{v}"] = (x @ x.T)[None]
    np.savez(f, **out)
for form in ("p8", "code"):
    for k in "ca":
        for s in S: put(A / f"stage406/bias_run/local/gram_{form}_{k}{s}.npz", own[k])
for s in S:
    put(A / f"stage408/local/gram_start{s}.npz", own["u"]); np.savez(A / f"stage406/u{s}.npz", code=r.standard_normal((2, 1552, 512)).astype(np.float32))
for a, b in (("p8c0", "c"), ("p8c1", "c"), ("p8c2", "c"), ("p8a", "a")): put(A / f"stage400/local/gram_{a}.npz", own[b])
for a, b in (("Rc0", "c"), ("Rc1", "c"), ("Rc2", "c"), ("Ra", "a")): put(A / f"stage384/local/gram_{a}.npz", own[b])
sys.exit(subprocess.run([sys.executable, "alike411.py", "run", str(A / "stage411"), "--adni", str(A), "--jobs", "2"]).returncode)
