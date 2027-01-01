"""Stage 398, ADDENDUM.md point 8: point 6 with fewer people, loudest patterns beside matched pairs, 64 or 128 patterns taken out.   python few398.py"""
import json
import multiprocessing as mp
import time

import numpy as np

import over398 as V
import quiet398 as Q

LIMIT = 2400


def main():
    t0, out = time.time(), {"readings": {}, "notes": {}}
    say = lambda *a: print(f"{time.time() - t0:5.0f} s", *a, flush=True)
    with np.load(V.OLD.format(6), allow_pickle=True) as b:
        names, own = json.loads(str(b["meta"]))["content_factor_names"], b["z_own"].astype(float)
    before, out["names"], scans = json.loads((V.S / "over.json").read_text())["readings"], names, {}
    for v, (f, _) in V.VIEWS.items():
        at = Q.voxels(f)
        scans[v] = Q.flat(Q.OLD, "train", f, at), Q.flat(Q.OLD, "test", f, at), at
    say("scans read")
    people = {f"1,121 people, draw {s}": V.H.DRAWS[f"draw{s}"] for s in range(3)}
    people["500 people"] = np.sort(np.random.default_rng([398, 5, 0]).permutation(2000)[:500])
    for who, rows in people.items():
        for k in (64, 128):
            if time.time() - t0 > LIMIT:
                return say("FEW DONE (stopped by the clock)")
            notes, _ = V.leftovers(scans, k=k, people=rows)
            codes, match, n = V.windows()
            out["notes"][f"{who}, {k} out"] = {"prediction": notes, "cubes": n, "match of pairs 1, 2, 4: training, new": match}
            jobs = [(form, v) for form in ("loudest", "pairs") for v in V.VIEWS]
            with mp.get_context("fork").Pool(4) as pool:
                for (form, v), r in zip(jobs, pool.imap(V.one, [([np.concatenate([x[:, :2] for x in codes[f][v]], 1).astype(float)], own) for f, v in jobs])):
                    name = f"{who}, {k} out, 2 {form}"
                    out["readings"].setdefault(name, {})[v] = r
                    say(f"{name:40s} {v:5s} " + " ".join(f"{q} {x:.3f}" for q, x in zip(names, r)))
            if k == 64 and who in before:
                far = max(abs(a - b) for v in V.VIEWS for a, b in zip(out["readings"][f"{who}, 64 out, 2 pairs"][v], before[who][v]))
                say(f"against point 6: {far:.1e}")
                if far > 1e-4:
                    raise SystemExit("STOP: point 6's readings do not come out again")
            (V.S / "few.json").write_text(json.dumps(out, indent=1) + "\n")
    say("FEW DONE")


if __name__ == "__main__":
    main()
