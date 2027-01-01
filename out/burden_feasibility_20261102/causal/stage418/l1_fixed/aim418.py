"""Stage 418, attempt L (rules: RULES_L.md): the code must also say the local detail. Beside the trainer's own losses, one straight-line layer a scan type reads fixed numbers of the person off the code
(standardised over the batch, as for the match): mean squared error over the numbers, the two scan types added. Used in training only; the layers are no part of the code.
The numbers come from targets418.py: people of the training split x (T1's 128, FLAIR's 128), each at mean 0 and spread 1. The layers start at 0, so the term starts at about 1 + 1."""
import local415
import numpy as np
import torch
from torch import nn

WEIGHT, AIMS = 4.0, ("both", "other")   # 4 x (1 + 1) = 8 at the start, against 2 ln 32 = 6.9 of the whole-brain match, which adds both directions


def switch_on(warm, targets, small, aim, say=print):
    """After this the trainer builds small matches that also hold the aim. small: weight of the small matches; aim: "both" (each code says both scans' numbers) or "other" (only the other scan's)."""
    if aim not in AIMS or targets.shape[1] % 2 or not np.isfinite(targets).all():
        raise SystemExit("REFUSED: another aim, or targets that are not finite pairs")
    per, last, bank = targets.shape[1] // 2, {}, warm.Bank
    columns = [np.arange(2 * per)] * 2 if aim == "both" else [np.arange(per, 2 * per), np.arange(per)]
    look = bank.images

    def images(self, indices, device):
        last["who"], last["people"] = np.asarray(indices), len(self)
        return look(self, indices, device)

    bank.images = images

    class WithAim(local415.SmallMatches):
        def __init__(self, units, *rest):
            super().__init__(units, *rest)
            self.say = nn.ModuleList(nn.Linear(units, len(c)) for c in columns)
            for layer in self.say:
                nn.init.zeros_(layer.weight), nn.init.zeros_(layer.bias)
            for v, c in enumerate(columns):
                self.register_buffer(f"numbers{v}", torch.as_tensor(targets[:, c], dtype=torch.float32), persistent=False)
            self.parts, self.steps, self.last = [0.0, 0.0, 0.0], 0, last

        def aims(self, pair):
            """Each scan type's mean squared error."""
            if last.get("people") != len(self.numbers0) or len(last["who"]) != pair.shape[1]:
                raise SystemExit("REFUSED: the last scans drawn are not this batch of training people")
            who, code = torch.as_tensor(last["who"], device=pair.device), local415.standard(pair)
            return [((self.say[v](code[v]) - getattr(self, f"numbers{v}")[who]) ** 2).mean() for v in range(2)]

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
    say(f"aim of stage 418: {2 * per} numbers, {aim}, weight {WEIGHT}; small matches at weight {small}", flush=True)
