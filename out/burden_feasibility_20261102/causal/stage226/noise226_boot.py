"""Stage 226's second noise check (simulated data only, before the rules): in noise226's stand-in, how often does box
224's own link to ADAS-13 and FAQ (embedded among the correlated scores, unlike a planted outcome) come back across
resamples of the subjects, at several strengths? Calibrates what a resampling frequency (R226d) says about a link's
size. --bootstrap draws with replacement (the first check, 16 Dec); the default is score226's 80% subsamples.

    python noise226_boot.py OUT.json [--jobs 4] [--resamples 20]
"""

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "stage225")]
import noise226 as N  # noqa: E402
import score226 as S  # noqa: E402
import numpy as np  # noqa: E402


def boot(data, names, key):
    """The first check's resample: a bootstrap (with replacement)."""
    rng = np.random.default_rng(key)
    idx = rng.integers(0, len(data), len(data))
    return [list(e) for e in S.S225.box_cognition(S.run_pc(data[idx], names)[0])]


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out")
    p.add_argument("--jobs", type=int, default=4)
    p.add_argument("--resamples", type=int, default=20)
    p.add_argument("--bootstrap", action="store_true")
    a = p.parse_args(argv)
    from joblib import Parallel, delayed

    rows = []
    for link in (0.03, 0.06, 0.10, 0.16):
        for wseed in (0, 1):
            data, names, _, _ = N.world(seed=wseed, link=link)
            full = S.S225.box_cognition(S.run_pc(data, names)[0])
            boots = Parallel(n_jobs=a.jobs, backend="loky")(
                delayed(boot if a.bootstrap else S.resample_run)(data, names, [S.SEED, 99, wseed, int(link * 1000), r])
                for r in range(a.resamples))
            f = S.resample_freq({0: boots})["0"]["freq"]
            row = {"link": link, "world": wseed, "full_sample": [list(e) for e in full],
                   "adas13": f.get("adas13-box224", 0.0), "faq": f.get("box224-faq", 0.0),
                   "other_box_cognition_mean": sum(v for k, v in f.items() if "box224" not in k)}
            rows.append(row)
            print(f"link {link:.2f} world {wseed}: full sample {row['full_sample']}; resamples adas13 "
                  f"{row['adas13']:.2f}, faq {row['faq']:.2f}; other box-cognition per resample "
                  f"{row['other_box_cognition_mean']:.2f}", flush=True)
    Path(a.out).write_text(json.dumps(rows, indent=1) + "\n")


if __name__ == "__main__":
    main()
