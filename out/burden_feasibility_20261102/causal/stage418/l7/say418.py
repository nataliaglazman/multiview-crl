"""Stage 418, yardstick 3 (rules: RULES_L7.md): attempt L's arm 2 with the 253 measures as its second task instead of the scan's local-detail patterns. One straight-line layer a scan type says the measures from the code
(standardised over the batch, as for the match): mean squared error over the measures that a labelled person of the batch has, the two scan types added. Everything else is aim418.py's."""
import local415
import numpy as np
import torch
from torch import nn

WEIGHT = 4.0   # aim418.WEIGHT


def noting(bank_class, notes):
    """The trainer's bank, which also notes who was asked for last."""
    class Noted(bank_class):
        def images(self, indices, *rest, **more):
            notes["who"], notes["bank"] = np.array(indices), self
            return super().images(indices, *rest, **more)
    return Noted


def switch_on(labels, there, notes, say=print):
    """labels: (training people, measures), 0 where missing; there: 1 where a person counts in training."""
    n, per = labels.shape

    class WithLabels(local415.SmallMatches):
        def __init__(self, units, *rest):
            super().__init__(units, *rest)
            self.say = nn.ModuleList(nn.Linear(units, per) for _ in range(2))
            for layer in self.say:
                nn.init.zeros_(layer.weight), nn.init.zeros_(layer.bias)
            self.register_buffer("labels", torch.as_tensor(labels, dtype=torch.float32), persistent=False)
            self.register_buffer("there", torch.as_tensor(there, dtype=torch.float32), persistent=False)
            self.parts, self.steps, self.counted = [0.0, 0.0, 0.0], 0, 0.0

        def forward(self, pair):
            self.seen = [None, None]
            who = notes["who"]
            if len(who) != pair.shape[1] or len(notes["bank"]) != n:
                raise SystemExit("REFUSED: the people last asked for are not this batch")
            code, who = local415.standard(pair), torch.as_tensor(who, device=pair.device)
            y, w = self.labels[who], self.there[who]
            t1, flair = (((self.say[v](code[v]) - y) ** 2 * w).sum() / w.sum().clamp(min=1.0) for v in range(2))
            for i, x in enumerate((pair.new_zeros(()), t1, flair)):
                self.parts[i] += float(x.detach())
            self.counted += float((w.sum(1) > 0).sum())
            self.steps += 1
            if self.steps % 50 == 0:
                say(f"parts of small: matches {self.parts[0] / 50:.4f} aim T1 {self.parts[1] / 50:.4f} FLAIR {self.parts[2] / 50:.4f}", flush=True)
                self.parts = [0.0, 0.0, 0.0]
            if self.steps == 50:
                say(f"people with labels in a batch, on average: {self.counted / 50:.1f}", flush=True)
            return WEIGHT * (t1 + flair)

    local415.SmallMatches, local415.WEIGHT = WithLabels, 1.0
    say(f"second task of stage 418: {per} measures a scan type, {int((there.sum(1) > 0).sum())} people with labels, weight {WEIGHT}", flush=True)
