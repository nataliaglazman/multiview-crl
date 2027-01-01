"""Stage 418, attempt G1 (rules: RULES_I.md): stage 415's small matches when people are mixed (the trainer's --imix, stage 201).
Each step one scan type (T1 on odd steps, FLAIR on even) is a blend, lam of person i and 1 - lam of person p(i). The trainer's own mixed loss answers the usual match; here the 256 small matches
are answered by the same blend: its code asks the other scan's boxes, and the other scan's codes ask the blend's boxes. The right answer is person i with weight lam and p(i) with 1 - lam.
At lam = 1 both are the losses without mixing (test418.py)."""
import local415
import torch
from torch.nn import functional as F


class MixedMatches(local415.SmallMatches):
    def watch(self, encoders):
        super().watch(encoders)
        self.blend = self.codes = None
        for view, net in enumerate(encoders):
            def keep(_, __, out, view=view):
                if not self.on and torch.is_grad_enabled():   # the blend's pass is the only one of a step made with the switch off
                    self.blend = (view, out)
            net.net[local415.LAYER].register_forward_hook(keep)

    def forward(self, pair):
        (view, maps), (mixed, other, partner, lam) = self.blend, self.codes
        self.blend = self.codes = None
        self.seen[view] = maps
        tables = self.scores(torch.stack([mixed, other] if view == 0 else [other, mixed]))   # tables[v]: codes of scan v ask, boxes of the other scan answer
        who = torch.arange(len(mixed), device=mixed.device)
        partner = torch.as_tensor(partner, device=mixed.device)
        second = {view: partner, 1 - view: torch.argsort(partner)}   # a person's second place among the blends is the row that holds them as partner
        pick = lambda s, t: F.cross_entropy(s.transpose(1, 2), t.expand(len(s), -1))
        return sum(lam * pick(s, who) + (1 - lam) * pick(s, second[v]) for v, s in enumerate(tables)) / 2


def switch_on(warm):
    """The trainer builds these small matches, and hands them the blend's codes as it computes its own mixed loss."""
    made, usual = [], warm.imix_infonce

    class Matches(MixedMatches):
        def __init__(self, *a):
            super().__init__(*a)
            made.append(self)

    def and_small(mixed, other, partner, lam, tau, sim):
        made[-1].codes = (mixed, other, partner, lam)
        return usual(mixed, other, partner, lam, tau, sim)

    local415.SmallMatches, warm.imix_infonce = Matches, and_small
