"""Stage 349 on made-up people, codes and reader's values: the parts, the rules and the recount in worlds with a known answer, and every gate. No real data.

  python trial349.py FOLDER            the trial
  python trial349.py FOLDER again      the same, with the parts that a stopped trial left in FOLDER
  python trial349.py FOLDER codes      only the networks' codes and curves, for the people of the banks in FOLDER/adni (mock349.sh)
"""
import contextlib
import csv
import io
import json
import os
import subprocess
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

import score345 as Q
import tiny349 as T

root = Path(sys.argv[1])
COUNTS = {"train": 1121, "val": 275, "test": 156}
HERE = Path(__file__).resolve().parent
LESS, SMALL, OPEN = "1 MM LEAVES LESS BIAS", "NO DIFFERENCE THAT COUNTS", "CANNOT TELL"
# share of the amount's own part that the labelled reader finds: T1 sharp, T1 blurred, FLAIR sharp, FLAIR blurred
WORLDS = {"as expected": ((0.61, 0.36, 0.86, 0.79), ([LESS], [LESS], [LESS])), "no loss at 2 mm": ((0.61, 0.61, 0.86, 0.86), ([SMALL], [SMALL], [SMALL])),
          "only T1 loses them": ((0.61, 0.36, 0.86, 0.86), ([LESS], [SMALL], [SMALL, OPEN]))}


def banks(adni):
    rng, first = np.random.default_rng(1), 0
    for x in ("bank_n4_192", "bank_n4_64"):
        (adni / x).mkdir(parents=True)
    with open(adni / "bank_n4_64/manifest.csv", "w") as f:
        w = csv.writer(f)
        w.writerow(["subject", "mask_ml_t1"])
        for s, n in COUNTS.items():
            ids = np.array([f"made-up-{first + i:04d}" for i in range(n)], dtype=object)
            np.save(adni / f"bank_n4_192/{s}_ids.npy", ids)
            w.writerows([i, 1500 + 120 * rng.standard_normal()] for i in ids)
            first += n


def codes(adni):
    """Codes that hold brain volume and nothing of the amount's own part, as stage 345 found."""
    for x in ("stage345/exports", "stage345/curves", "stage349/parts"):
        (adni / x).mkdir(parents=True, exist_ok=True)
    n, volume, _, _, ids = T.people(adni)
    at = np.cumsum([len(x) for x in ids.values()])[:-1]
    for i, (d, s) in enumerate((d, s) for d in Q.ARMS for s in Q.SEEDS):
        rng, stop = np.random.default_rng([2, i]), 2000 * (1 + i)
        (adni / f"stage345/curves/{d}_{T.KIND}_s{s}.json").write_text(json.dumps({"stop": stop}))
        x = np.stack([0.5 * volume[:, None] * rng.standard_normal(32) + rng.standard_normal((len(volume), 32)) for _ in Q.VIEWS]).astype(np.float32)
        np.savez(adni / f"stage345/exports/{Q.run_name(d, T.KIND, s)}_step{stop:05d}.npz", **{f"code_{k}": v for k, v in zip(ids, np.split(x, at, axis=1))},
                 **{f"ids_{k}": v for k, v in ids.items()}, meta=json.dumps({"step": stop, "units": 32}))


def values(adni, world, shares):
    """What a reader with these shares would say: the own part seen through noise, and in the blurred scan through more of the same noise."""
    rng = np.random.default_rng(3)
    _, _, own, _, _ = T.people(adni)
    out, group = {}, {}
    for v, view in enumerate(Q.VIEWS):
        noise, seen = 0.0, 0.0
        for d, share in zip(("sharp", "blurred"), shares[2 * v : 2 * v + 2]):
            more = 1 / share - 1 - seen
            noise, seen = noise + np.sqrt(more) * rng.standard_normal(len(own)), 1 / share - 1
            out[f"{view}; {d}"] = share * (own + noise)
            group[f"{view}; {d}"] = share
    np.savez(root / f"{world}.npz", **out)
    (root / f"{world}.json").write_text(json.dumps({"new people": group, "training people": group}))


def one(job):
    adni, world, way = job
    part = root / world / f"{way}.npz"
    if not part.exists():
        with contextlib.redirect_stdout(io.StringIO()):
            T.bias(part, way, adni, root / f"{world}.npz")


def rule(world, out="result.json"):
    text = io.StringIO()
    with contextlib.redirect_stdout(text):
        T.rule(root / world / out, root / world, root / f"{world}.json")
    return json.loads((root / world / out).read_text()), text.getvalue()


def recount(world, result="result.json"):
    """What the second program prints, and for every question the answer that stands."""
    run = subprocess.run([sys.executable, str(HERE / "recount349.py"), str(root / world / result), "--adni", str(root / "adni"), "--readings", str(root / f"{world}.npz")], capture_output=True, text=True)
    rows = [line.split(" | ") for line in run.stdout.splitlines()]
    return run, {row[0]: row[-1] for row in rows if len(row) == 4}


def alone():
    """Nobody's own label reaches the value that the labelled reader gives them; everybody else's may."""
    rng, n = np.random.default_rng(4), 60
    seen = {k: rng.standard_normal((90, p)) for k, p in (("same", 10), ("each", 20), ("region", 30))}
    volume, own = rng.standard_normal(90), seen["same"][:, 0] + 0.5 * rng.standard_normal(90)
    before = T.everyone(seen, volume, own, n)
    for who in (3, 41, 75):
        changed = own.copy()
        changed[who] += 100
        after = T.everyone(seen, volume, changed, n)
        assert after[who] == before[who] and (np.delete(after, who) == np.delete(before, who)).all() == (who >= n), who
    print(f"nobody is read by a fit that knows their label; the reader finds {1 - ((own - before) ** 2).sum() / ((own - own.mean()) ** 2).sum():.2f}")


if __name__ == "__main__":
    adni = root / "adni"
    if sys.argv[2:] == ["codes"]:
        codes(adni)
        raise SystemExit(print("CODES WRITTEN"))
    alone()
    go_on = sys.argv[2:] == ["again"]
    if not go_on:
        root.mkdir(parents=True, exist_ok=False)
        banks(adni)
        codes(adni)
    T.STUDIES = 100
    for world, (shares, words) in WORLDS.items():
        if not (go_on and (root / world).exists()):
            (root / world).mkdir()
            values(adni, world, shares)
        with Pool(int(os.environ.get("TRIAL_JOBS", 4))) as pool:
            pool.map(one, [(adni, world, way) for way in T.LIST], chunksize=1)
        r, text = rule(world)
        found = [r["words"][f"reader; {h}"] for h in T.SCANS]
        assert all(r["gates"].values()) and all(x in y for x, y in zip(found, words)) and all(r["words"][f"code; {h}"] in (SMALL, OPEN) for h in T.SCANS), (world, r["gates"], r["words"])
        again, stands = recount(world)
        assert again.returncode == 0 and again.stdout.endswith("RECOUNT DONE\n"), again.stdout + again.stderr[-2000:]
        # two programs that differ count as "cannot tell", which is right only where that is a known answer
        known = {f"reader, {h}": w for h, w in zip(T.SCANS, words)} | {f"code, {h}": [SMALL, OPEN] for h in T.SCANS}
        assert all(any(stands[q].startswith(w) for w in w_all) for q, w_all in known.items()), again.stdout
        print(f"world '{world}': {', '.join(f'{h} ' + stands[f'reader, {h}'] for h in T.SCANS)}; {again.stdout.splitlines()[-2]}", flush=True)
        if world == "as expected":
            print(text, "\n", again.stdout, flush=True)
    # every gate stops the reading
    folder = root / "as expected"

    def spoil(way, **new):
        path = folder / f"{way}.npz"
        keep, part = path.read_bytes(), dict(np.load(path))
        np.savez(path, **{**part, **{k: f(part[k]) for k, f in new.items()}})
        r, text = rule("as expected", "bad.json")
        path.write_bytes(keep)
        assert not all(r["gates"].values()) and text.endswith("NOTHING IS READ\n") and "BIAS LEFT" not in text, (way, new)
        print("stopped by:", [k for k, ok in r["gates"].items() if not ok])

    spoil("reader_T1_sharp_1", price=lambda x: x + 1e-6)
    spoil("truth", gentle=lambda x: x + 0.05)
    spoil("shuffled", gentle=lambda x: x - 0.1)
    for change, why in ((lambda r: r["left"]["gentle"].update({"code_T1_sharp": [9, 9, 9]}), "RECOUNT FAILS"), (lambda r: r["words"].update({"reader; T1": SMALL}), "programs differ")):
        r = json.loads((folder / "result.json").read_text())
        change(r)
        (folder / "bad.json").write_text(json.dumps(r))
        again, stands = recount("as expected", "bad.json")
        assert why in again.stdout and (why == "RECOUNT FAILS" or stands["reader, T1"].startswith(OPEN)), again.stdout
        print("the second program notices:", why)
    print("TRIAL DONE")
