"""Stage 342, after the result: the practice worlds at ADNI's 272 people, for several regional shares of the measures. Made-up data only.   python size342.py OUT.json"""
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import own_region as R

SOURCE = (Path(__file__).parent / "own_region.py").read_text()


def one(job):
    part, t, people = job
    space = {"__name__": "copy"}
    exec(SOURCE.replace('"faint": 0.2', f'"faint": {part}'), space)
    codes, y = space["world"]("faint" if part else "uneven", people, 2000 + t)
    d = R.analyse(codes, y, t, 300)
    return {"part": part, "people": people, "try": t, **{k: d[k] for k in ("word", "K", "L", "r2")}}


if __name__ == "__main__":
    with Pool(12) as pool:
        rows = pool.map(one, [(p, t, 272) for p in (0, 0.2, 0.3, 0.4, 0.5) for t in range(6)], chunksize=1)
    Path(sys.argv[1]).write_text(json.dumps(rows))
    for p in (0, 0.2, 0.3, 0.4, 0.5):
        q = [r for r in rows if r["part"] == p]
        print(p, [r["word"] for r in q].count("promising"), "of", len(q), "K", *(f"{r['K'][0]:.3f}" for r in q), "L", *(f"{r['L'][0]:.3f}" for r in q), "block", f"{q[0]['r2']['block']:.2f}", flush=True)
