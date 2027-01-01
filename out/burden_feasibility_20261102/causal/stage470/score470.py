"""Stage 470. Use the frozen ADNI people, reader, outcome weights and draws."""
import argparse
from types import SimpleNamespace
import json
from pathlib import Path

import numpy as np
from joblib import Parallel, delayed

import all371 as groups
import levels_real418 as reader
import own447 as prior
import own418 as own
import read384 as R

SEEDS = own.SEEDS
ARMS = {"o": "contrast", "j": "auto", "k": "local"}
CONTROL = {"j": "auto", "k": "local"}


def config():
    for k, model in ARMS.items():
        def path(seed, model=model):
            backbone = "aerecon5" if model == "auto" else "aeenc5"
            return "stage470/exports/" + prior.ONE.format(model+"470", backbone, seed)
        prior.KINDS[k] = (model, 512, path)
        for seed in SEEDS:
            prior.SHA.pop(f"{k}{seed}", None)


def values(out, label, how, target, weights):
    column = 253 if target == "own" else 0
    d = []
    for s in SEEDS:
        raw = np.load(out / f"reads/{label}{s}_{how}.npy", mmap_mode="r")
        if raw.shape != (1001, 516) or not np.isfinite(raw).all():
            raise ValueError("incomplete reader output")
        d.append((1 - raw[:, column:column+253]) @ weights)
    return np.asarray(d)


def known(a):
    """Only work with old codes until the old scores come back."""
    own.gate(a)
    p = R.people_of(a.o, "all")
    counts = len(p.y), int(p.held.sum()), len(p.folds)
    if counts != (982, 272, 5):
        raise ValueError(f"unexpected people {counts}")
    prior.codes(a.o, a.adni, "o")
    own.reads(a.o, [f"o{s}" for s in SEEDS], a.jobs)
    w = own.measures()
    expected = json.loads((Path(prior.__file__).parent / "known447.json").read_text())["plain"]["o"]
    errors = []
    with np.load(a.adni / "stage447/now/draws.npz") as old:
        for h in own.HOWS:
            whole = values(a.o, "o", h, "whole", w["all"])
            errors.append(float(np.max(abs(whole[:, 0] - expected[h]))))
            for row in w:
                got = values(a.o, "o", h, "own", w[row])
                errors.append(float(np.max(abs(got - old[f"o|{h}|{row}"]))))
    if not np.all(np.asarray(errors) < .0001):
        raise ValueError("previous reference did not reproduce")
    print("REFERENCE PASSES", max(errors), flush=True)
    return max(errors)


def bias_one(out, name):
    reader.SETS[name] = [name]
    reader.bias_one(out, name)


def bias(a):
    (a.o / "bias").mkdir(exist_ok=True)
    Parallel(n_jobs=min(9, a.jobs))(delayed(bias_one)(a.o, f"{k}{s}") for k in ARMS for s in SEEDS)
    w = own.measures()["all"]
    data, price = {}, None
    for k in ARMS:
        for i, s in enumerate(SEEDS):
            n = f"{k}{s}"
            with np.load(a.o / f"bias/{n}_0_side.npz") as z:
                if price is None:
                    price = z["price"]
                if not np.allclose(z["price"], price, rtol=0, atol=1e-9):
                    raise ValueError("unmatched simulated studies")
                if not np.allclose(z["unread"], np.load(a.o / f"reads/{n}_side.npy")[:, :253], rtol=0, atol=1e-7):
                    raise ValueError("bias used another reader")
                for key in ("bias", "usual"):
                    data.setdefault(f"{k}|side|{key}|all", np.empty((3, 1001)))[i] = z[key] @ w
    reference = a.o / "reference"
    (reference / "bias").mkdir(exist_ok=True)
    Parallel(n_jobs=3)(delayed(bias_one)(reference, f"o{s}") for s in SEEDS)
    with np.load(a.adni / "stage420/bias_draws.npz") as old:
        col = list(old["groups"]).index("253, families alike")
        for key in ("bias", "usual"):
            ref = np.stack([np.load(reference / f"bias/o{s}_0_side.npz")[key] @ w for s in SEEDS])
            if not np.allclose(ref, old["a_" + key][:, :, col], rtol=0, atol=.0005):
                raise ValueError("old bias mismatch")
    return data


def collect(a):
    w = own.measures() | {g: groups.weights(g) for g in groups.FAMILIES}
    return {f"{k}|{h}|{target}|{row}": values(a.o, k, h, target, weights)
            for k in ARMS for h in own.HOWS for target in ("own", "whole") for row, weights in w.items()}


def audit(a):
    """Group diagnostics only. Use a common deterministic permutation on the two scans."""
    p = R.people_of(a.o, "all")
    info = {}
    for s in SEEDS:
        records = {}
        for k in ARMS:
            name = f"{ARMS[k]}_s{s}"
            log = (a.adni / f"stage470/logs/{name}.log").read_text().splitlines()
            starts = [x.split()[1] for x in log if x.startswith("neighbours462 ")]
            if not starts:
                raise ValueError("no neighbourhood record")
            records[k] = starts
            curve = json.loads((a.adni / f"stage470/curves/{name}.json").read_text())["curve"]
            brief = dict(validation=curve[-1]["small"]["validation"]["right"],
                         training=curve[-1]["small"]["training"]["right"], rebuilds=len(starts))
            if k == "j":
                ratios = {int(line.split()[1]): list(map(float, line.split()[2:])) for line in log if line.startswith("ratio462 ")}
                requested, reached = np.asarray([ratios[t] for t in sorted(ratios)]).T
                brief.update(target=float(np.exp(np.log(requested).mean())), achieved=float(np.exp(np.log(reached).mean())),
                             after_warmup=float(np.exp(np.log(reached[20:] / requested[20:]).mean())))
            info[name] = brief
        if not records["j"][0] == records["k"][0] == records["o"][0]:
            raise ValueError("different first neighbourhoods")
        info[f"shared_rebuilds_{s}"] = len(set(records["j"]) & set(records["k"]))
    perm = np.random.default_rng(462).permutation(len(p.rows))
    for k in ARMS:
        code, _ = R.code_file(a.adni / prior.KINDS[k][2](42))
        x = code.copy()
        x[:, p.rows] = code[:, p.rows[perm]]
        n = f"shuffle{k}"
        reader.save(a.o, n, list(x), p)
        own.read_one(a.o, n, "side")
        info[n] = float(own.of(a.o / "reads", n, "side", own.measures()["all"])[0])
        if not info[n] < .03:
            raise ValueError("shuffled read unexpectedly high")
    return info


def summarize(draws):
    if not all(x.shape == (3, 1001) and np.isfinite(x).all() for x in draws.values()):
        raise ValueError("invalid group draws")
    out = {}
    for name, ref in draws.items():
        if not name.startswith("o|"):
            continue
        for k in CONTROL:
            x = draws[k + name[1:]]
            flip = name.split("|")[2] in ("bias", "usual")
            out[ARMS[k] + name[1:]] = own.lead(x, ref) if flip else own.lead(ref, x)
    v, l = [out[f"{k}|side|own|all"] for k in ("auto", "local")]
    proceed = (v["lead"] >= .015 and v["interval"][0] > 0 and min(v["each network"]) > 0 and l["lead"] > 0)
    return dict(edge_1mm=bool(proceed), comparisons=out)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("adni", type=Path)
    p.add_argument("o", type=Path)
    p.add_argument("--jobs", type=int, default=14)
    a = p.parse_args()
    a.o.mkdir(parents=True, exist_ok=True)
    old = SimpleNamespace(o=a.o / "reference", adni=a.adni, jobs=a.jobs)
    error = known(old)
    for d in ("local","reads"):
        (a.o / d).mkdir(exist_ok=True)
    for f in ("people.npz", "own.npz"):
        dest = a.o / "local" / f
        if not dest.exists():
            dest.symlink_to((old.o / "local" / f).resolve())
    config()
    prior.codes(a.o, a.adni, ARMS)
    own.reads(a.o, [f"{k}{s}" for k in ARMS for s in SEEDS], a.jobs)
    checks = audit(a)
    data = collect(a)
    data.update(bias(a))
    result = summarize(data)
    result.update(reference_error=error, checks=checks)
    np.savez_compressed(a.o / "groups.npz", **data)
    (a.o / "result.json").write_text(json.dumps(result, indent=2, allow_nan=False))
    print("SCORE PASSES", flush=True)


if __name__ == "__main__":
    main()
