"""Stage 481 (RULES.md): stage 476's network with two changes: the numbers to say are pull481.py's (weakly shared patterns turned down further), and both codes answer through ONE layer.
Everything else is run476.py's own training, called as it is.
  python run481.py train ASKED BANK RUN cold STEPS EVERY ...
  python run481.py check REPORT LOG PARTNER_REPORT SEED STEPS EVERY OUT.json"""
import hashlib
import re
import sys
from pathlib import Path

import run476 as G
import runl418 as R

SHAS = {"run476": "92777f9d93ff", "pairs476": "62b88bbc77b8", "runl418": "7d9d98c47e12"}   # run476.py checks the trainer and the task itself


def named(run):
    if not re.search(r"_aimalign481_c512_20k_j1p5_", Path(run).name):
        raise SystemExit(f"REFUSED: {run} is not a run of stage 481")
    return "random", 0.0


R.named = G.named = named


def one_layer(local415, say=print):
    """Call after aim418.switch_on. The second layer is made and dropped, so that every random draw is that of stage 476's run."""
    from torch import nn

    class OneLayer(local415.SmallMatches):
        def __init__(self, units, *rest):
            super().__init__(units, *rest)
            self.say = nn.ModuleList([self.say[0]] * 2)
            numbers = sum(p.numel() for p in self.say.parameters())
            if self.say[0] is not self.say[1] or numbers != (units + 1) * self.say[0].out_features:
                raise SystemExit("REFUSED: the answer layer is not one")
            say(f"stage 481: one answer layer for both codes, {units} to {self.say[0].out_features}", flush=True)

    local415.SmallMatches = OneLayer


def train(asked, *arguments):
    import aim418
    import local415
    import pairs476

    sha = {m.__name__: hashlib.sha256(Path(m.__file__).read_bytes()).hexdigest()[:12] for m in (G, pairs476, R)}
    if sha != SHAS:
        raise SystemExit(f"REFUSED: other programs than stage 476's: {sha}")
    two = aim418.switch_on

    def switch_on(*a, **k):
        two(*a, **k)
        one_layer(local415)

    aim418.switch_on = switch_on
    return G.train(asked, *arguments)


if __name__ == "__main__":
    what, *rest = sys.argv[1:]
    sys.exit({"train": train, "check": R.check}[what](*rest))
