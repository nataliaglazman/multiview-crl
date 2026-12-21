"""Test mixed-model complementarity against four width-matched controls."""

from itertools import combinations, permutations

import numpy as np
import paired_inputs as inputs
from paired_inputs import labels, reader, require

CONTROLS = ("R", "A", "RR", "AA")
REFERENCE = {"whole": (192, 0.285, 0.247), "own": (37, 0.233, 0.189)}


def combine(codes, train, width=512):
    require(width % 2 == 0, "pair width must split evenly")
    arms = {k: list(v) for k, v in labels.LABS.items()}
    reps = {k: inputs.as_rep(x, train) for k, x in codes.items()}
    reduced = {k: inputs.components(x, train, width // 2) for k, x in codes.items()}
    for pair in ("RR", "AA", "RA"):
        arms[pair] = []
        indices = permutations(range(3), 2) if pair == "RA" else combinations(range(3), 2)
        for i, j in indices:
            left, right = arms[pair[0]][i], arms[pair[1]][j]
            key = left + "+" + right
            arms[pair].append(key)
            reps[key] = inputs.as_rep(np.concatenate([reduced[left], reduced[right]], axis=2), train)
    require([len(arms[k]) for k in (*CONTROLS, "RA")] == [3, 3, 3, 3, 6], "pair counts")
    require(len(reps) == 18 and all(r[1] == width for r in reps.values()), "unmatched widths")
    return reps, arms


def summary(result, arms):
    scores, runs, views = {}, {}, {}
    for key, group in arms.items():
        point, runs[key], views[key] = reader.code_stats(result, group)
        scores[key] = np.vstack([point, reader.code_boot(result, group)])
        require(np.isfinite(runs[key]).all(), "nonfinite feature score")
    return scores, runs, views


def reference(table, image, group, train, scores):
    import width

    res = reader.read_group(
        {"image": image}, group.rows, train, group.y, reader.predict_k("old"), boot_seed=reader.BOOT_SEED_FS
    )
    mask = np.maximum(*(res["r2"]["image"][v]["kernel"] for v in reader.VIEWS)) >= width.READABLE
    count, r, a = REFERENCE[table]
    values = [float(scores[k][0, mask].mean()) for k in ("R", "A")]
    require(
        mask.sum() == count and np.allclose(values, [r, a], rtol=0, atol=0.002), "stage 281 reference " + table
    )
    return {"readable": int(mask.sum()), "R": values[0], "A": values[1]}


def estimate(values):
    return dict(
        point=float(values[0]), ci=np.percentile(values[1:], [2.5, 97.5]).tolist() if len(values) > 950 else None
    )


def compare(scores, mixed_runs, primary=False):
    """Input vectors start with the observed value, then aligned bootstrap draws."""
    valid = np.isfinite(np.stack(list(scores.values()))).all(axis=0)
    require(valid[0] and (not primary or valid.all()), "invalid primary or point estimate")
    scores = {k: v[valid] for k, v in scores.items()}
    mixed = scores["RA"]
    out = dict(
        means={k: float(v[0]) for k, v in scores.items()},
        deltas={k: estimate(mixed - scores[k]) for k in CONTROLS},
        draws=int(valid.sum() - 1),
    )
    for name, group in (("singles", CONTROLS[:2]), ("pairs", CONTROLS[2:]), ("gain", CONTROLS)):
        best = np.maximum.reduce([scores[k] for k in group])
        out[name] = estimate(mixed - best)
    wins = int(sum(mixed_runs > best[0]))
    out["pair_wins"] = wins
    point, ci = out["gain"]["point"], out["gain"]["ci"]
    if primary:
        require(ci is not None, "insufficient primary draws")
        verdict = "unresolved"
        if point >= 0.01 and ci[0] > 0 and wins >= 4:
            verdict = "complementary for anatomy"
        elif ci[1] < 0.01:
            verdict = "worse" if ci[1] < 0 else "no useful gain at .01"
        out["verdict"] = verdict
    else:
        out["candidate"] = bool(ci is not None and mixed[0] >= 0.10 and point >= 0.05 and ci[0] > 0 and wins >= 4)
    return out


def family_summary(features):
    out = {}
    for fam in sorted({f["family"] for f in features}):
        rows = [f for f in features if f["family"] == fam]
        out[fam] = dict(
            n=len(rows),
            candidates=sum(f["candidate"] for f in rows),
            means={key: float(np.mean([f["means"][key] for f in rows])) for key in (*CONTROLS, "RA")},
        )
    return out


def analyse(codes, groups, train, image, width=512):
    import score260

    reps, arms = combine(codes, train, width)
    table_scores, table_runs, features, checks, tables = [], [], [], {}, {}
    for index, g in enumerate(groups):
        fs = index < 2
        score260.RECORD.clear()
        with np.errstate(divide="ignore", invalid="ignore"):
            res = reader.read_group(
                reps,
                g.rows,
                train,
                g.y,
                reader.predict_k("wide"),
                cov=g.cov,
                boot_seed=reader.BOOT_SEED_FS if fs else reader.BOOT_SEED,
            )
            scores, runs, views = summary(res, arms)
        if fs:
            table = labels.TABLES[index]
            checks[table] = reference(table, image, g, train, scores)
            table_scores.append({k: v.mean(axis=1) for k, v in scores.items()})
            table_runs.append(runs["RA"].mean(axis=1))
            tables[table] = compare(table_scores[-1], table_runs[-1], primary=True)
            tables[table].pop("verdict")
        for j, (name, fam) in enumerate(zip(g.names, g.families)):
            row = compare({k: x[:, j] for k, x in scores.items()}, runs["RA"][:, j])
            features.append(
                dict(
                    name=name,
                    family=fam,
                    held=res["held"],
                    runs={k: x[:, j].tolist() for k, x in runs.items()},
                    views={k: x[:, j].tolist() for k, x in views.items()},
                    **row
                )
            )
        print("features scored", len(features), flush=True)
    means = {k: (table_scores[0][k] + table_scores[1][k]) / 2 for k in arms}
    primary = compare(means, np.mean(table_runs, axis=0), primary=True)
    return dict(
        verdict=primary["verdict"],
        primary=primary,
        tables=tables,
        reference=checks,
        arms=arms,
        views=reader.VIEWS,
        families=family_summary(features),
        features=features,
    )


if __name__ == "__main__":
    args = inputs.arguments()
    codes, groups, _, image, meta = inputs.load(args, image=True)
    inputs.save(args, meta, analyse(codes, groups, meta["subjects"]["train"], image))
