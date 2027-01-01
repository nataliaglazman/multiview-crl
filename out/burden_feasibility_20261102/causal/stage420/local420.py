"""Stage 420 (rules: causal/stage420/NOTES.md): stage 415's small matches with the answers from the SAME scan type.

One scan's code asks, in each of stage 212's 256 boxes, for the same person's box in that same scan type's 8 mm layer. The answers come from a second look: the unmoved scan moved again by its own
random shift and turn (LOOK "second"), or from the pass the code itself came from (LOOK "same"). Questions, heads, boxes, temperature and the heads' start are stage 415's (local415.py, imported).

Weight: a number (stage 415's 4), or SHARE: the small matches' part of the gradient at the code is held at stage 415's own, measured in its saved networks (whole420.py share). Then the weight is
set at step 1 and corrected every 50 steps; it is a buffer of the heads, so that a stopped run goes on with it.
"""
import numpy as np
import torch
from torch.nn import functional as F

import local415 as L

WEIGHT, SHARE, LOOK = None, None, None  # set by whole420.py: one of the first two; "second" or "same"
EVERY, PULL = 50, .7  # the weight's corrections: how often, and how much of the way (in logs); at .2 it lagged behind by a factor of 40 after 400 steps on made-up scans


def settings():
    return f"own scan, {LOOK} look, " + (f"weight {WEIGHT}" if SHARE is None else f"share {SHARE:.6g}")


class OwnMatches(L.SmallMatches):
    def __init__(self, units, channels, weight):
        super().__init__(units, channels, weight)
        self.register_buffer("now", torch.tensor(float("nan") if WEIGHT is None else float(WEIGHT)))
        self.steps = 0

    def second(self, encoders, images):
        """The 8 mm layers of a second look: only the first two convolutions are run."""
        half = len(images) // 2
        self.seen = [net.net[: L.LAYER + 1](images[v * half : (v + 1) * half]) for v, net in enumerate(encoders)]

    def scores(self, pair):
        """As stage 415's, but scan v's questions are answered by scan v."""
        code, answers = L.standard(pair), self.answers()
        out = []
        for view in range(2):
            ask = self.ask[view](code[view]).view(pair.shape[1], -1, L.SMALL).transpose(0, 1)
            out.append(torch.bmm(F.normalize(L.standard(ask), dim=-1), F.normalize(answers[view], dim=-1).transpose(1, 2)) / L.TAU)
        return out

    def add(self, loss, term, code, step):
        """The training loss with the small matches in it. With SHARE, first bring the weight to where the small matches' gradient at the code is SHARE times the main loss's."""
        if SHARE is not None and (step == 1 or step % EVERY == 0):
            want = SHARE / max(ratio(term, loss, code), 1e-12)
            old = float(self.now)
            self.now.fill_(want if step == 1 else float(np.exp((1 - PULL) * np.log(old) + PULL * np.log(want))))
            if not np.isfinite(float(self.now)):
                raise SystemExit("REFUSED: the small matches' weight is not finite")
        return loss + self.now * term


def ratio(term, loss, code):
    """Size (root mean square) of the gradient of `term` at the code over that of `loss`."""
    a, b = (torch.autograd.grad(x, code, retain_graph=True)[0].float().square().mean().sqrt() for x in (term, loss))
    return float(a / b)


def prepare(model, units, args):
    if (WEIGHT is None) == (SHARE is None) or LOOK not in ("second", "same"):
        raise SystemExit("REFUSED: one weight or one share, and which look")
    old, L.SmallMatches, L.WEIGHT = L.SmallMatches, OwnMatches, settings()  # the same boxes, checks and random start as stage 415
    try:
        return L.prepare(model, units, args)
    finally:
        L.SmallMatches, L.WEIGHT = old, None


@torch.no_grad()
def look(small, model, pool, banks, units, device, move, batch=32):
    """Stage 415's early warning for own-scan answers: code of the unmoved scan; answers from a moved second look (fixed moves), or from the same pass. No random stream touched. Group numbers only."""
    was = [(m, m.training) for m in (model, pool, small)]
    for m, _ in was:
        m.eval()
    out = {"weight now": float(small.now)}
    for name, bank in banks.items():
        order, rng = np.random.default_rng(415).permutation(len(bank))[: L.CHECK], np.random.default_rng(420)
        loss, right = [], []
        for i in range(0, len(order) - batch + 1, batch):
            x = bank.images(order[i : i + batch], device)
            small.on = LOOK == "same"
            code = torch.cat([part.flatten(1) for part in pool.pooled(model._encode(x, 2, None))])
            small.on = False
            if LOOK == "second":
                small.second((model.encoder, model.encoder_v1), move(x, rng))
            a, b = small.losses(torch.stack(code[:, :units].chunk(2)))
            loss.append(a)
            right.append(b)
        a, b = torch.stack(loss).mean(0), torch.stack(right).mean(0)
        out[name] = {"loss": round(float(a.mean()), 4), "right": round(float(b.mean()), 4), "right T1": round(float(b[0].mean()), 4), "right FLAIR": round(float(b[1].mean()), 4),
                     "boxes above twice chance": int((b.mean(0) > 2 / batch).sum())}
    for m, flag in was:
        m.train(flag)
    return out
