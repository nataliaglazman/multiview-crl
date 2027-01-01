"""Only aggregate inputs. Recreate comparison tables, paired intervals and the plot."""

import csv
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
MODELS = ("Contrastive", "Local only", "Autoencoder")
MAIN = {"motion": 1, "scanner": 8}
KS = (1, 2, 4, 8, 16)
LINEAR = (
    "distance",
    "shared",
    "individual",
    "linear_whole",
    "linear_independent",
    "linear_faint",
    "variance_left",
)
ANATOMY = ("whole", "independent", "faint")
ALL = (*LINEAR, "bias", *ANATOMY)


def source(name):
    with np.load(HERE / (name + ".npz")) as d:
        return {k: d[k] for k in d.files}


def paired(a):
    """For each bootstrap column draw the same three seed indices across arms."""
    ix = np.random.default_rng(473).integers(3, size=(1000, 3))
    b = a[ix, np.arange(1, 1001)[:, None]].mean(1)
    return np.concatenate([a[:, 0].mean(0, keepdims=True), b])


def interval(a):
    return [a[0], *np.quantile(a[1:], [0.025, 0.975])]


def write(name, rows):
    with (HERE / name).open("w") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def tables():
    linear, b, n, m = map(source, ("linear", "bias", "nonlinear", "matched"))
    rows, comp, edge, controls = [], [], [], []
    for task, k0 in MAIN.items():
        j = KS.index(k0)

        def fetch(label):
            return np.concatenate([linear[task + "_" + label], b[task + "_" + label][..., None]], axis=-1)

        intact = np.concatenate([fetch("intact"), n["intact"][:, :, 0]], axis=-1)
        learned = np.concatenate([fetch("learned")[:, :, j], n[task + "_main"][:, :, 0]], axis=-1)
        rand = np.concatenate([fetch("control"), n[task + "_random"].mean(2)], axis=-1)
        assert np.max(abs(fetch("random").mean(2)[:, :, j] - fetch("control")[:, :, 0])) < 1e-10
        assert np.max(abs(m[task].mean(2)[:, :, 6] - learned[:, :, 0, 6])) < 1e-10
        assert all(np.isfinite(a).all() for a in [intact, learned, rand])
        for i, name in enumerate(MODELS):
            base = dict(task=task, model=name)

            def row(k, kind, vals):
                rows.append(dict(**base, k=k, removal=kind, **{col: x for col, x in zip(ALL, vals)}))

            row(0, "intact", intact[i, :, 0].mean(0))
            for t, k in enumerate(KS):
                x = list(fetch("learned")[i, :, t, 0].mean(0))
                r = list(fetch("random")[i, :, :, t].mean((0, 1)))
                if k == k0:
                    x.extend(learned[i, :, 0, -3:].mean(0))
                    r.extend(rand[i, :, 0, -3:].mean(0))
                else:
                    h = [g for g in KS if g != k0].index(k)
                    x.extend(n[task + "_other"][i, :, h, 0].mean(0))
                row(k, "learned", x)
                row(k, "random", r)
            row(k0, "matched", m[task][i].mean((0, 1)))
            before, after, control = [paired(x[i]) for x in (intact, learned, rand)]

            def comparison(label, a):
                mid, lo, hi = interval(a)
                comp.append(dict(**base, k=k0, comparison=label, estimate=mid, low=lo, high=hi))

            for t, col in enumerate(ALL):
                comparison(col + " learned - intact", after[:, t] - before[:, t])
                comparison(col + " learned - random", after[:, t] - control[:, t])
                if t < 3:
                    comparison(col + " % reduction vs intact", 100 * (1 - after[:, t] / before[:, t]))
                    comparison(col + " % reduction vs random", 100 * (1 - after[:, t] / control[:, t]))
            for group, z in (("random", fetch("random")[i, :, :, j]), ("matched", m[task][i])):
                for t, col in enumerate(LINEAR):
                    sims = z[..., t].mean(0)
                    controls.append(
                        dict(
                            **base,
                            k=k0,
                            removal=group,
                            metric=col,
                            mean=sims.mean(),
                            minimum=sims.min(),
                            maximum=sims.max(),
                            learned_lower_than=int(np.sum(after[0, t] < sims)),
                            learned_lower_seed_pairs=int((learned[i, :, 0, t] < z[..., t].mean(1)).sum()),
                        )
                    )
        for i, name in enumerate(MODELS[1:], 1):
            for condition, a in (("intact", intact), ("learned", learned), ("random", rand)):
                for j1, metric in enumerate(ALL):
                    mid, lo, hi = interval(paired(a[0] - a[i])[:, j1])
                    edge.append(
                        dict(
                            task=task,
                            k=0 if condition == "intact" else k0,
                            removal=condition,
                            metric=metric,
                            comparison="Contrastive - " + name,
                            estimate=mid,
                            low=lo,
                            high=hi,
                        )
                    )
    write("sweep.csv", rows)
    write("paired.csv", comp)
    write("leads.csv", edge)
    write("controls.csv", controls)
    return rows


if __name__ == "__main__":
    tables()
