"""Stage 418, attempt L (rules: RULES_L.md): the code must also say the local detail. Beside the trainer's own losses, one straight-line layer a scan type reads the 128 loudest local-detail patterns of the
very scan that its network was shown, after the random move (fly418.py), off the code (standardised over the batch, as for the match): mean squared error over the numbers, the two scan types added.
Used in training only; the layers are no part of the code. They start at 0, so the term starts at about 1 + 1."""
import local415
import torch
from torch import nn

WEIGHT = .43   # .43 x (1 + 1) = .86 at the start, against .74 of the rebuilding loss (stage 344, seed 42): 1.16 times, as attempt L's 8 against 6.9


def switch_on(small, flies, say=print):
    """After this the trainer builds small matches that also hold the aim. small: weight of the small matches; flies: fly418.Fly of T1 and of FLAIR."""
    per = flies[0].matrix.shape[1]

    class WithAim(local415.SmallMatches):
        def __init__(self, units, *rest):
            super().__init__(units, *rest)
            self.say, self.fly = nn.ModuleList(nn.Linear(units, per) for _ in range(2)), nn.ModuleList(flies)
            for layer in self.say:
                nn.init.zeros_(layer.weight), nn.init.zeros_(layer.bias)
            self.parts, self.steps, self.shown = [0.0, 0.0, 0.0], 0, [None, None]

        def watch(self, encoders):
            """Also keep what enters each network, in the pass that the trainer makes anyway."""
            super().watch(encoders)
            for view, net in enumerate(encoders):
                def keep(_, inputs, view=view):
                    if self.on:
                        self.shown[view] = inputs[0].detach()
                net.register_forward_pre_hook(keep)

        def aims(self, pair):
            """Each scan type's mean squared error."""
            shown, self.shown = self.shown, [None, None]
            if any(x is None or x.shape[:2] != (pair.shape[1], 1) for x in shown):
                raise SystemExit("REFUSED: the scans that the networks were shown are not this batch's")
            code = local415.standard(pair)
            return [((self.say[v](code[v]) - self.fly[v](shown[v])) ** 2).mean() for v in range(2)]

        def forward(self, pair):
            matches = super().forward(pair) if small else pair.new_zeros(())
            if not small:
                self.seen = [None, None]
            t1, flair = self.aims(pair)
            for i, x in enumerate((matches, t1, flair)):
                self.parts[i] += float(x.detach())
            self.steps += 1
            if self.steps % 50 == 0:   # the trainer's own line shows the sum of the two terms
                say(f"parts of small: matches {self.parts[0] / 50:.4f} aim T1 {self.parts[1] / 50:.4f} FLAIR {self.parts[2] / 50:.4f}", flush=True)
                self.parts = [0.0, 0.0, 0.0]
            return small * matches + WEIGHT * (t1 + flair)

    local415.SmallMatches, local415.WEIGHT = WithAim, 1.0   # the trainer adds 1 x what forward gives
    say(f"aim of stage 418: {per} numbers a scan type, of the scan as shown, {flies[0].kind}, weight {WEIGHT}; small matches at weight {small}", flush=True)
