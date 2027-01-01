"""Stage 426 (rules: RULES.md): what is added to F16's training in one parcel. Used through stage 420's trainer copy (warm.py 554f7c5bbcae, byte for byte), which asks the module local420 for its addition: `switch_on`
puts this stage's in its place.
S: stage 420's own-scan small matches (local420.py and local415.py, unchanged), with the parcel's 16 boxes, at the 8 mm layer (third convolution, as stage 421).
T: one straight line a scan type from the code, standardised over the batch, says the loudest fine-detail patterns of the very picture that the network was shown (detail426.py). Thrown away after training."""
import local415 as L
import local420 as O
import numpy as np
import torch
from torch import nn

L.LAYER = 5  # the third convolution's GELU in FlatEncoder.net
CELL, CHANNELS, BOXES = 8, 64, 16


def switch_on(arm, weight, region, boxes, task=None, sha=None):
    O.WEIGHT, O.SHARE = float(weight), None
    O.LOOK = {"S": "second", "T": "same"}[arm]
    if arm == "S":
        with np.load(boxes) as d:
            label = d[f"{region}_boxes"]
        O.settings = lambda: f"{region}: {BOXES} own boxes, own scan, second look, weight {O.WEIGHT}"
        O.prepare = lambda model, units, args: prepare(model, args, lambda: O.OwnMatches(units, CHANNELS, L.shares(label, CELL)), f"small matches: {BOXES} boxes, own scan, second look, weight {O.WEIGHT}")
    else:
        O.settings = lambda: f"{region}: fine detail as shown, patterns {sha}, weight {O.WEIGHT}"
        O.prepare = lambda model, units, args: prepare(model, args, lambda: FineTask(units, task), f"fine-detail task: {[len(t.mean) for t in task]} patterns, weight {O.WEIGHT}")
        O.look = look


def prepare(model, args, build, said):
    third = [m for m in model.encoder.net if isinstance(m, nn.Conv3d)][2]
    if model.encoder.net[L.LAYER - 1] is not third or third.out_channels != CHANNELS or args.recon_only:
        raise SystemExit("REFUSED: another network")
    with torch.random.fork_rng(devices=[]):  # every later draw is as in a run without the addition
        torch.manual_seed(args.seed + 41500)
        small = build()
    small.watch((model.encoder, model.encoder_v1))
    print(said, flush=True)
    return small.to(args.device)


class FineTask(nn.Module):
    def __init__(self, units, task):
        super().__init__()
        self.task = nn.ModuleList(task)
        self.say = nn.ModuleList(nn.Linear(units, len(t.mean)) for t in task)
        for layer in self.say:
            nn.init.zeros_(layer.weight), nn.init.zeros_(layer.bias)
        self.on, self.shown = False, [None, None]

    def watch(self, encoders):
        """Keep the pictures that enter each network, in the pass that the trainer makes anyway."""
        for view, net in enumerate(encoders):
            def keep(_, inputs, view=view):
                if self.on:
                    self.shown[view] = inputs[0].detach()
            net.register_forward_pre_hook(keep)

    def errors(self, pair):
        """Each scan type's mean squared error, and that of saying nothing."""
        shown, self.shown = self.shown, [None, None]
        if any(x is None or x.shape[:2] != (pair.shape[1], 1) for x in shown):
            raise SystemExit("REFUSED: the pictures that the networks were shown are not this batch's")
        code, want = L.standard(pair), [t(x) for t, x in zip(self.task, shown)]
        return [((self.say[v](code[v]) - want[v]) ** 2).mean() for v in range(2)], [(w**2).mean() for w in want]

    def forward(self, pair):
        return sum(self.errors(pair)[0])

    def add(self, loss, term, code, step):
        return loss + O.WEIGHT * term


@torch.no_grad()
def look(small, model, pool, banks, units, device, move, batch=32):
    """How well the task is solved on moved pictures (fixed moves), training and held-out people. No random stream touched. Group numbers only."""
    was = [(m, m.training) for m in (model, pool, small)]
    for m, _ in was:
        m.eval()
    out = {}
    for name, bank in banks.items():
        order, rng, rows = np.random.default_rng(415).permutation(len(bank))[: L.CHECK], np.random.default_rng(426), []
        for i in range(0, len(order) - batch + 1, batch):
            small.on = True
            code = torch.cat([part.flatten(1) for part in pool.pooled(model._encode(move(bank.images(order[i : i + batch], device), rng), 2, None))])
            small.on = False
            rows.append(torch.stack([torch.stack(x) for x in small.errors(torch.stack(code[:, :units].chunk(2)))]))
        error, nothing = torch.stack(rows).mean(0)
        out[name] = {"error T1": round(float(error[0]), 4), "error FLAIR": round(float(error[1]), 4), "saying nothing T1": round(float(nothing[0]), 4), "saying nothing FLAIR": round(float(nothing[1]), 4)}
    for m, flag in was:
        m.train(flag)
    return out
