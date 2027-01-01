"""Stage 387: train some settings back to back without reading them (rest387.py KEY KEY ...), or read them afterwards on the processor (rest387.py read KEY ...). Same runs as run387.py."""
import json
import sys
import time

import numpy as np

import run387 as R

if __name__ == "__main__":
    if sys.argv[1] == "read":
        import inspect
        import torch
        torch.set_num_threads(2)
        exec(inspect.getsource(R.read).replace('"cuda"', '"cpu"'), R.__dict__)
        for key in sys.argv[2:]:
            name, shared, units = R.SETTINGS[key]
            R.read(R.RUNS / key, name, shared); print("READ", key, flush=True)
    else:
        assert json.loads((R.HERE / "out/scenes.json").read_text())["passes"]
        for f in ("disc", "stripes"):
            d = np.load(R.RUNS / f"ALL-11_{f}/reads.npz")
            kept = int((d["r2"][d["steps"].tolist().index(20000), :, :, R.N.FACTORS.index(f)].min(1) >= R.KEEP).sum())
            print("CHECK 1", f, kept, flush=True)
            assert kept <= 2, "check 1 fails"
        R.T.S, R.T.READS = R.N, R.READS
        for key in sys.argv[1:]:
            name, shared, units = R.SETTINGS[key]
            t = time.time()
            R.N.SHARED["now"], R.T.UNITS = shared, units
            R.T.train(name, "match", "random", range(1, 11), 50000, R.RUNS / key, device="cuda")
            print(f"TRAINED {key} {time.time() - t:.0f} s", flush=True)
