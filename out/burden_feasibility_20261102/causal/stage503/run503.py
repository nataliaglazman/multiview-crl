"""Stage 503 (RULES.md): stage 418's attempt 24 with one change. The usual match sees people as they are; the second question (say the OTHER scan's fine detail) is asked only about blends of two people.
Each step draws one share and one partner for every person of the batch (one ring, so nobody is their own partner). Person and partner are blended alike in T1 and in FLAIR, after the random moves of the match, so
no new move is drawn. Each blended scan goes through its own network, and its code must say the detail of the blended scan of the other type. The trainer, the match and the detail are stage 418's programs, byte for byte.
  python run503.py train TARGETS BANK RUN cold STEPS EVERY ...
  python run503.py check REPORT LOG PARTNER_REPORT SEED STEPS EVERY OUT.json     the run is stage 333's but for its second question; writes its curves"""
import hashlib
import re
import sys
from pathlib import Path

import numpy as np

import runl418 as R

SHAS = {"aim418": "a5887a0f0fba", "fly418": "299c41162b95", "runl418": "7d9d98c47e12"}   # runl418.py itself checks the trainer and the match


def named(run):
    if not re.search(r"_aimblend503_c512_20k_j1p5_", Path(run).name):
        raise SystemExit(f"REFUSED: {run} is not a run of stage 503")
    return "local", 0.0


R.named = named


def drawn(seed, step, n):
    """The share and the partners of one training step: from the step alone, so that a run that goes on after a stop draws the same."""
    rng = np.random.default_rng([503, seed, step])
    share, ring = float(rng.beta(1.0, 1.0)), rng.permutation(n)
    partner = np.empty(n, int)
    partner[ring] = np.roll(ring, 1)
    return share, partner


def blended(local415, seed, say=print):
    """Call after aim418.switch_on: the same task, layers and weight, asked about blends."""
    import torch

    class Blended(local415.SmallMatches):
        def aims(self, pair):
            shown, self.shown = self.shown, [None, None]
            if any(x is None or x.shape[:2] != (pair.shape[1], 1) for x in shown):
                raise SystemExit("REFUSED: the scans that the networks were shown are not this batch's")
            share, partner = drawn(seed, int(self.done), pair.shape[1])
            partner = torch.as_tensor(partner, device=pair.device)
            both, was, self.on = [share * x + (1 - share) * x[partner] for x in shown], self.on, False
            code = local415.standard(torch.stack([net(x).flatten(1) for net, x in zip(self.nets, both)]))
            self.on = was
            return [((self.say[v](code[v]) - self.fly[1 - v](both[1 - v])) ** 2).mean() for v in range(2)]

    local415.SmallMatches = Blended
    say("stage 503: the second question is asked only about blends of two people, one share a step (uniform), one ring of partners; the match sees people as they are", flush=True)


def train(targets, *arguments):
    import aim418
    import fly418
    import local415

    sha = {m.__name__: hashlib.sha256(Path(m.__file__).read_bytes()).hexdigest()[:12] for m in (aim418, fly418, R)}
    if sha != SHAS:
        raise SystemExit(f"REFUSED: other programs than stage 418's: {sha}")
    seed, plain = int(arguments[arguments.index("--seed") + 1]), aim418.switch_on

    def switch_on(*a, **k):
        plain(*a, **k)
        blended(local415, seed)

    aim418.switch_on = switch_on
    return R.train(targets, *arguments)


if __name__ == "__main__":
    what, *rest = sys.argv[1:]
    sys.exit({"train": train, "check": R.check}[what](*rest))
