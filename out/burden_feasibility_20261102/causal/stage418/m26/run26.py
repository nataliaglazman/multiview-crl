"""Stage 418, attempt 26 (rules: RULES_26.md).
  python run26.py targets BANK OUT.npz                          no network: the patterns that the second task asks for
  python run26.py train own|other|none TARGETS BANK RUN cold STEPS EVERY ...      stage 415's warm.py with the scans held on the card"""
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

MOST, LOOKS = int(os.environ.get("M26_PATTERNS", 256)), {1000, 2000, 4000}
VIEWS = ("t1_04", "flair")
who = lambda bank: hashlib.sha256(np.load(f"{bank}/train_zc.npy").tobytes()).hexdigest()


def targets(bank, out):
    """targets418.py's file for these scans, 'local' only."""
    import fly418
    import local418 as D
    import look418 as K

    train = [np.load(f"{bank}/train_{v}.npy", mmap_mode="r") for v in VIEWS]
    n, scaled, fixed = len(train[0]), D.T.scaled, {}
    K.N_FIT = D.K.N_FIT = n
    for v, x in enumerate(train):
        x = np.asarray(x, np.float32)
        shape, seen = x.shape[1:], []
        (at, y), = K.flat([x])

        def noted(m):
            mean, sd = m[:n].mean(0, dtype=np.float64), m[:n].std(0, dtype=np.float64)
            seen.append((mean, np.maximum(sd, np.percentile(sd, K.LOW))))
            return scaled(m)

        D.T.scaled = noted
        maps = D.seven(at, y, shape, own=False)
        D.T.scaled = scaled
        got = K.patterns(maps)
        z = got["numbers"].double().numpy()[:, :MOST]
        mean, sd = z.mean(0), z.std(0)
        here = dict(kind="local", shape=np.array(shape), matrix=got["patterns"][:MOST].T.numpy(), middle=maps.mean(0, dtype=np.float64).astype(np.float32), mean=mean, sd=sd, brain=at[K.spreads(y)[0]],
                    average=np.concatenate([m for m, _ in seen]), spread=np.concatenate([s for _, s in seen]))
        few = np.linspace(0, n - 1, 20).astype(int)
        mine, z = fly418.Fly(here)(torch.from_numpy(x[few])[:, None]).numpy(), (z - mean) / sd
        r = min(float(np.corrcoef(mine[:, k], z[few, k])[0, 1]) for k in range(MOST))
        print(json.dumps({"scan": VIEWS[v], "numbers": MOST, "the card's version, lowest r": r, "largest gap": float(np.abs(mine - z[few]).max())}), flush=True)
        if not r >= .99:
            raise SystemExit("A CHECK FAILS: the version for the card gives other numbers")
        fixed |= {f"{k}_{v}": q for k, q in here.items()}
    np.savez(out, who=who(bank), **fixed)
    print("TARGETS DONE", flush=True)


def train(kind, file, *arguments):
    import fly418
    import local415
    import region305
    import warm

    bank, run = arguments[0], Path(arguments[1])
    if hashlib.sha256(Path(warm.__file__).read_bytes()).hexdigest()[:12] != "f08825ef319e" or (kind != "none") != (f"_second{kind}418_" in run.name) or "--real" in arguments:
        raise SystemExit("REFUSED: another trainer, or a run with another name")
    edge = np.load(f"{bank}/train_flair.npy", mmap_mode="r").shape[1]
    whole = np.ones((edge,) * 3, bool)
    warm.Bank = region305.region_bank(warm.Bank, whole)
    plain = warm.Bank.whole.images
    held, rows = warm.Bank(bank, "val", "t1_04", 40), np.arange(0, 40, 5)[::-1].copy()
    if not torch.equal(held.images(rows, warm.pick_device()), plain(held, rows, warm.pick_device()).float()):
        raise SystemExit("REFUSED: the scans on the card are not the bank's")

    def prepare(model, units, args):
        """local415.prepare for scans without boxes: eight cubes stand in, the small matches have weight 0."""
        half = np.arange(edge) * 2 // edge
        labels = half[:, None, None] * 4 + half[None, :, None] * 2 + half[None, None, :]
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(args.seed + 41500)
            small = local415.SmallMatches(units, model.encoder.net[local415.LAYER - 1].out_channels, local415.shares(labels))
        small.watch((model.encoder, model.encoder_v1))
        return small.to(args.device)

    local415.prepare = prepare
    if kind == "none":
        class Nothing(local415.SmallMatches):
            def forward(self, pair):
                self.seen = [None, None]
                return pair.new_zeros(())
        local415.SmallMatches, local415.WEIGHT = Nothing, 0.0
    else:
        import aim_other as aim   # stage 418's l9 version

        with np.load(file) as d:
            if str(d["who"]) != who(bank):
                raise SystemExit("REFUSED: patterns of other people")
            flies = [fly418.Fly({k[:-2]: d[k] for k in d.files if k.endswith(f"_{v}")}) for v in range(2)]
        people = {}
        for name, split in (("training people", "train"), ("other people", "val")):
            scans = [np.load(f"{bank}/{split}_{v}.npy", mmap_mode="r") for v in VIEWS]
            few = np.linspace(0, len(scans[0]) - 1, min(400, len(scans[0]))).astype(int)
            people[name] = [np.asarray(x[few], np.float32) for x in scans]
        aim.switch_on(0.0, flies, None, None, people)
        base, last = local415.SmallMatches, int(arguments[3])

        class Second(base):
            def aims(self, pair):
                if kind == "own":   # each code is asked for the scan that its own network was shown
                    code = local415.standard(pair)
                    shown, self.shown = self.shown, [None, None]
                    if any(x is None or x.shape[:2] != (pair.shape[1], 1) for x in shown):
                        raise SystemExit("REFUSED: the scans that the networks were shown are not this batch's")
                    return [((self.say[v](code[v]) - self.fly[v](shown[v])) ** 2).mean() for v in range(2)]
                return super().aims(pair)

            def wanted(self, shown):
                told = super().wanted(shown)
                return told[::-1] if kind == "own" else told

            def forward(self, pair):
                if int(self.done) + 1 in {*LOOKS, last}:
                    self.done += 1
                    self.look(pair)
                    self.done -= 1
                return super().forward(pair)

        local415.SmallMatches = Second
        os.environ["S418_TASK_EVERY"] = str(10 ** 9)   # only the steps of the rules
        print(f"attempt 26: each code says its {'own' if kind == 'own' else 'OTHER'} scan's {len(flies[0].mean)} numbers", flush=True)
    sys.argv = [warm.__file__, *arguments]
    return warm.main()


if __name__ == "__main__":
    what, *rest = sys.argv[1:]
    sys.exit({"targets": targets, "train": train}[what](*rest))
