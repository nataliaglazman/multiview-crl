"""Test mixed-model complementarity against four width-matched controls."""

import hashlib
import json
from itertools import combinations, permutations
from pathlib import Path
from tempfile import NamedTemporaryFile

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


def fingerprint(codes, groups, train, image, width):
    """Bind checkpoints to the scorer, ordered inputs and split. Keep only a digest."""
    digest = hashlib.sha256()
    for source in (__file__, inputs.__file__, reader.__file__, labels.__file__):
        digest.update(Path(source).read_bytes())

    def add(value):
        if isinstance(value, np.ndarray):
            digest.update(str((value.dtype, value.shape)).encode())
            digest.update(np.ascontiguousarray(value).tobytes())
        else:
            digest.update(json.dumps(value, allow_nan=False).encode())
        digest.update(b"\0")

    add([train, width, list(codes)])
    for value in codes.values():
        add(value)
    for value in image or ():
        add(value)
    for g in groups:
        for value in (g.rows, g.names, g.families, g.y, g.cov):
            add(value)
    return digest.hexdigest()


def encode(data):
    return json.dumps(data, allow_nan=False, separators=(",", ":"))


def publish(path, data):
    text = encode(data)
    require(not labels.SUBJECT_ID.search(text), "subject ID in checkpoint")
    with NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as temp:
        temp.write(text)
    Path(temp.name).replace(path)


def score_group(index, g, train, image, reps, arms):
    import score260

    fs = index < 2
    features = []
    result = dict(features=features)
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
        result["reference"] = reference(labels.TABLES[index], image, g, train, scores)
        result["scores"] = {k: v.mean(axis=1).tolist() for k, v in scores.items()}
        result["mixed_runs"] = runs["RA"].mean(axis=1).tolist()
    for j, (name, fam) in enumerate(zip(g.names, g.families)):
        row = compare({k: x[:, j] for k, x in scores.items()}, runs["RA"][:, j])
        features.append(
            dict(
                name=name,
                family=fam,
                held=res["held"],
                runs={k: x[:, j].tolist() for k, x in runs.items()},
                views={k: x[:, j].tolist() for k, x in views.items()},
                **row,
            )
        )
    return result


def analyse(codes, groups, train, image, width=512, checkpoint_dir=None):
    reps, arms = combine(codes, train, width)
    table_scores, table_runs, features, checks, tables = [], [], [], {}, {}
    if checkpoint_dir is not None:
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
        signature = fingerprint(codes, groups, train, image, width)
    for index, g in enumerate(groups):
        path = checkpoint_dir / f"group_{index:03}.json" if checkpoint_dir is not None else None
        restored = path is not None and path.exists()
        if restored:
            saved = json.loads(path.read_text())
            require(saved["signature"] == signature and saved["index"] == index, "checkpoint inputs changed")
            result = saved["result"]
            require(hashlib.sha256(encode(result).encode()).hexdigest() == saved["digest"], "damaged checkpoint")
        else:
            result = score_group(index, g, train, image, reps, arms)
        if index < 2:
            table = labels.TABLES[index]
            checks[table] = result["reference"]
            table_scores.append({k: np.asarray(v) for k, v in result["scores"].items()})
            table_runs.append(np.asarray(result["mixed_runs"]))
            tables[table] = compare(table_scores[-1], table_runs[-1], primary=True)
            tables[table].pop("verdict")
        features.extend(result["features"])
        if path is not None and not restored:
            digest = hashlib.sha256(encode(result).encode()).hexdigest()
            publish(path, dict(signature=signature, index=index, digest=digest, result=result))
        if index == 1:
            means = {k: (table_scores[0][k] + table_scores[1][k]) / 2 for k in arms}
            primary = compare(means, np.mean(table_runs, axis=0), primary=True)
            if checkpoint_dir is not None:
                publish(
                    checkpoint_dir / "anatomy.json",
                    dict(partial=True, primary=primary, tables=tables, reference=checks),
                )
        print("features scored", len(features), "restored" if restored else "computed", flush=True)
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
    report = analyse(codes, groups, meta["subjects"]["train"], image, checkpoint_dir=args.out / "checkpoints")
    inputs.save(args, meta, report)
