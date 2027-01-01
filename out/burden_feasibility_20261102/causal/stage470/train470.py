"""Stage 470. The second movement is keyed to the training step, never to the person."""
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.checkpoint import checkpoint


def maps(net, clean, key):
    """Checkpoint only early convolutions and movement. Normalisation still sees all 32 answers."""
    import warm

    layers = net.net[:6]

    def chunk(x, i):
        second = warm.jitter(x, 3., 3., np.random.default_rng([*key, i]))
        return layers(second)

    return torch.cat([checkpoint(chunk, x, i, use_reentrant=False) if torch.is_grad_enabled()
                      else chunk(x, i) for i, x in enumerate(clean.split(8))])


def configure(arm, seed, schedule, warm):
    import local427 as U
    import local464 as C
    from whole464 import Given

    raw, old_end, old_look = U.Unmoved.one, U.Unmoved.end, U.look
    if arm == "auto":
        data = json.loads(Path(schedule).read_text())
        if data["seed"] != seed or not data["validated"]:
            raise ValueError("unverified calibration")
        steps = [r["step"] for r in data["steps"]]
        logs = np.log([r["ratio"] for r in data["steps"]])
        U.SHARE = float(np.exp(logs[0]))
        description = "auto, " + hashlib.sha256(Path(schedule).read_bytes()).hexdigest()[:16]
    else:
        U.WEIGHT = 4.
        description = f"{arm}, 4.0"

    def one(self, view, code, net, picture):
        if self.training:
            key = [seed + 42000, self.step, view]
        else:
            key = [42000, self.eval_count // 2, view]
            self.eval_count += 1
        return raw(self, view, code, Given(maps(net, picture, key)), None)

    def look(small, *args):
        small.eval_count = 0
        return old_look(small, *args)

    def term(small, encoders, pair, clean):
        return sum(small.one(v, pair[v], net, x)[0].mean()
                   for v, (net, x) in enumerate(zip(encoders, clean.chunk(2)))) / 2

    def end(self):
        if not self.sizes:
            return old_end(self)
        U.SHARE = float(np.exp(np.interp(self.step, steps, logs)))
        ratio = np.sqrt(np.sum(self.sizes, axis=0))
        t = old_end(self)
        achieved = float(self.now) * ratio[0] / ratio[1]
        if not np.isfinite(achieved) or achieved <= 0:
            raise ValueError("non-finite gradient ratio")
        print("ratio462", self.step, U.SHARE, achieved, flush=True)
        return t

    nearest = warm.cb.nearest_neighbours
    def trace(*args, **kwargs):
        result = nearest(*args, **kwargs)
        print("neighbours462", hashlib.sha256(np.asarray(result).tobytes()).hexdigest(), flush=True)
        return result

    warm.cb.nearest_neighbours = trace
    U.settings = C.settings = lambda: "independent second movement, " + description
    U.look = C.look = look
    C.term = term
    U.Unmoved.one = one
    if arm == "auto":
        U.Unmoved.end = end


def calibrate(run, path, seed):
    from calibrate import share
    trial = os.environ.get("TRIAL470") == "synthetic"
    path = Path(path)
    temp = path.with_suffix(".tmp")
    share(run, temp, 2 if trial else 20)
    data = json.loads(temp.read_text())
    rows = data["steps"]
    measured = np.array([[r["usual match"], r["small matches"]] for r in rows])
    records = np.array([r["logged"] for r in rows])
    error = np.abs(np.log(measured.mean(0) / records.mean(0)))
    if (len(rows) != 10 or not np.all(error <= (5 if trial else .3))
            or not all(np.isfinite(r["ratio"]) and r["ratio"] > 0 for r in rows)
            or [r["step"] for r in rows] != [i * (10 if trial else 2000) for i in range(1, 11)]):
        raise ValueError(f"invalid calibration {error}")
    data.update(seed=int(seed), validated=True, log_error=error.tolist())
    temp.write_text(json.dumps(data, indent=1, allow_nan=False))
    temp.replace(path)
    print("REFERENCE PASSES", error)


def main(arm, seed, path, *args):
    import warm

    if arm == "measure":
        return calibrate(args[0], path, seed)
    if (arm not in ("contrast", "local", "auto") or ("--recon-only" in args) != (arm == "auto")
            or args[args.index("--seed")+1] != seed or "--fifth-conv" not in args):
        raise ValueError("wrong arm or seed")
    configure(arm, int(seed), path, warm)
    sys.argv = [warm.__file__, *args]
    return warm.main()


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:]))
