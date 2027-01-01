"""Only aggregate R², checkpoint diagnostics and accuracy leave the scoring job."""

import json
from pathlib import Path
import sys

import numpy as np
from joblib import Parallel, delayed

import score462 as S

# Single letters preserve the saved reader's run naming convention.
LETTERS = {0: "d", 1: "g", 2: "h", 4: "i", 8: "j"}
ROWS = {"whole": ("whole", "all"), "independent": ("own", "all"), "faint": ("own", "faint")}


def configure():
    S.config()
    for x, k in LETTERS.items():
        if x == 8:
            continue

        def path(seed, x=x):
            return "stage475/exports/" + S.prior.TWO.format(f"r475x{x}_own256share_c512", "aerecon", seed)

        assert k not in S.prior.KINDS and k != "m"
        S.prior.KINDS[k] = (f"reconstruction {x}/8", 512, path)


def diagnostics(A, x, s):
    name = f"auto_s{s}" if x == 8 else f"x{x}_s{s}"
    origin = A / ("stage462" if x == 8 else "stage475")
    c = json.loads((origin / f"curves/{name}.json").read_text())["curve"]
    steps = list(range(0, 20001, 2000))
    assert [r["step"] for r in c] == steps
    out = {
        "local": [r["small"]["validation"]["right"] for r in c],
        "training": [r["small"]["training"]["right"] for r in c],
        "coefficient": [r["small"]["weight now"] for r in c[1:]],
    }
    if x:
        out["recon"] = [r["heldout_recon"] for r in c]
        g = json.loads((A / f"stage475/gradients/x{x}_s{s}.json").read_text())
        assert g["seed"] == s and g["eighths"] == x and g["batches"] == 20 and max(g["log_error"]) <= 0.3
        assert [r["step"] for r in g["rows"]] == steps[1:]
        np.testing.assert_allclose([r["w"] for r in g["rows"]], out["coefficient"], rtol=1e-6, atol=0)
        out["gradients"] = g["rows"]
        if x < 8:
            rec = {}
            for line in (origin / f"logs/{name}.log").read_text().splitlines():
                if line.startswith("training475 "):
                    _, step, values = line.split(" ", 2)
                    rec[int(step)] = json.loads(values)
            assert sorted(rec) == [1, *range(200, 20001, 200)]
            out["online"] = {
                key: {
                    m: np.mean([rec[i][key][j] for i in sorted(rec) if i > 1])
                    for j, m in enumerate(
                        ("cosine", "negative", "weighted_ratio", "reverses_local", "reverses_recon")
                    )
                }
                for key in rec[1]
            }
    return out


def read(A, O, jobs=12):
    configure()
    for name in ("reads", "local"):
        (O / name).mkdir(exist_ok=True, parents=True)
    for file in ("people.npz", "own.npz"):
        link = O / "local" / file
        if not link.exists():
            link.symlink_to((A / "stage418five/local" / file).resolve())
    p = S.R.people_of(O, "all")
    if (len(p.y), int(p.held.sum()), len(p.folds)) != (982, 272, 5):
        raise ValueError("unexpected people")
    w = S.own.measures()

    def compute(xs):
        letters = [LETTERS[x] for x in xs]
        S.prior.codes(O, A, letters)
        Parallel(n_jobs=jobs)(delayed(S.own.read_one)(O, f"{k}{s}", "side") for k in letters for s in S.SEEDS)
        return {
            f"x{x}_{label}": S.values(O, LETTERS[x], "side", target, w[group])
            for x in xs
            for label, (target, group) in ROWS.items()
        }

    saved = compute([8])
    with np.load(A / "stage462/score/groups.npz") as prev:
        for label, (target, group) in ROWS.items():
            np.testing.assert_allclose(saved[f"x8_{label}"], prev[f"j|side|{target}|{group}"], rtol=0, atol=1e-7)
            for name, k in (("original_local", "k"), ("contrastive", "o")):
                saved[f"{name}_{label}"] = prev[f"{k}|side|{target}|{group}"]
    print("REFERENCE PASSES", flush=True)
    saved.update(compute([0, 1, 2, 4]))
    assert all(a.shape == (3, 1001) and np.isfinite(a).all() for a in saved.values())
    np.savez_compressed(O / "groups.npz", **saved)
    return saved


def main(A):
    A = Path(A)
    O = A / "stage475/score"
    saved = read(A, O)
    metrics = {str(x): [diagnostics(A, x, s) for s in S.SEEDS] for x in LETTERS}
    for x in LETTERS:
        for u, v in zip(metrics[str(x)], metrics["8"]):
            np.testing.assert_allclose(u["coefficient"], v["coefficient"], rtol=1e-6, atol=0)
    effects = {
        f"x{x}_{key}": S.own.lead(saved[f"x{x}_{key}"], saved[f"x0_{key}"]) for x in LETTERS for key in ROWS
    }
    (O / "report.json").write_text(json.dumps(dict(effects=effects, metrics=metrics), allow_nan=False))
    print("SCORE PASSES", flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
