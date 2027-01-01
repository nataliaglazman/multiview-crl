"""Stage 407: people 150-299 as well (RULES.md, Practice: the halves differed by more than .05). check407.chunk, unchanged; the first 150 are copied.
    python more407.py main|s302a|s283h OLD NEW WORKERS"""
import sys
which, old, new = sys.argv[1:4]; workers = int(sys.argv[4])
if which != "main":
    sys.argv = [sys.argv[0], which]
    import draw_spot407 as W
    K, bank = W.K, str(W.BANK)
else:
    import check407 as K
    bank = str(K.D / "bank_causal_nofield_fixedpos")
import json, time, numpy as np
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
old, new = Path(old), Path(new); note = json.loads((old / "draw.json").read_text()); assert note["people"] == 150 and Path(note["bank"]).resolve() == Path(bank).resolve()
new.mkdir(exist_ok=False); keys = K.KEYS + (tuple(f"{k}_res" for k in K.KEYS) if note["residual"] else ()); m = len(K.MOVES); t = time.time()
for k in keys: np.lib.format.open_memmap(new / f"{k}.npy", mode="w+", dtype=np.float16, shape=(300, m, 2, 64, 64, 64)).flush()
kept = np.lib.format.open_memmap(new / "kept.npy", mode="w+", dtype=bool, shape=(300, m)); kept[:150] = np.load(old / "kept.npy"); kept.flush(); rows = []
with ProcessPoolExecutor(workers) as pool:
    jobs = [pool.submit(K.chunk, (str(new), bank, s, min(s + 9, 300), note["residual"], note["options"])) for s in range(150, 300, 9)]
    for k in keys:
        a, b = np.load(old / f"{k}.npy", mmap_mode="r"), np.load(new / f"{k}.npy", mmap_mode="r+")
        for s in range(0, 150, 10): b[s : s + 10] = a[s : s + 10]
        b.flush()
    print(f"first 150 copied, {time.time() - t:.0f} s", flush=True)
    for j in jobs: rows += j.result(); print(f"drawn {len(rows)} of 150, {time.time() - t:.0f} s", flush=True)
r = np.array(rows).max(0); kept = np.load(new / "kept.npy"); one = lambda i, k: max(note[k], float(r[i]))
note.update(people=300, redraw_differs_scan=one(0, "redraw_differs_scan"), redraw_differs_residual=one(1, "redraw_differs_residual"), zero_move_differs=one(2, "zero_move_differs"), kept=dict(zip(map(" ".join, K.MOVES), kept.sum(0).tolist())))
(new / "draw.json").write_text(json.dumps(note, indent=1)); print(json.dumps(note)); print("DRAWN", which, flush=True)
