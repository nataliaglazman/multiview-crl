"""Stage 418, attempt L4, the backup: attempt L's aim when people are mixed (the trainer's --imix, stage 201; mixed418.py for the small matches). Each step one scan type is a blend, lam of person i and
1 - lam of person p(i). The blend's code must say the blend of the two people's numbers, with the same shares; the other scan's code says person i's own. Needs g1's warm.py, which allows --imix with this network.
At lam = 1 it is attempt L's loss (test_mixaim418.py)."""
import aim418
import local415
import mixed418
import torch


def switch_on(warm, targets, small, aim, say=print):
    mixed418.switch_on(warm)
    aim418.switch_on(warm, targets, small, aim, say)
    whole = local415.SmallMatches

    class Mixed(whole):
        def forward(self, pair):
            (view, _), (mixed, other, partner, lam) = self.blend, self.codes
            self.mix = view, partner, lam
            loss = super().forward(torch.stack([mixed, other] if view == 0 else [other, mixed]))
            self.blend = self.codes = self.mix = None
            return loss

        def aims(self, pair):
            view, partner, lam = self.mix
            if self.last.get("people") != len(self.numbers0) or len(self.last["who"]) != pair.shape[1]:
                raise SystemExit("REFUSED: the last scans drawn are not this batch of training people")
            who, code, out = torch.as_tensor(self.last["who"], device=pair.device), local415.standard(pair), []
            for v in range(2):
                numbers = getattr(self, f"numbers{v}")
                aim = numbers[who]
                if v == view:
                    aim = lam * aim + (1 - lam) * numbers[who[torch.as_tensor(partner, device=who.device)]]
                out.append(((self.say[v](code[v]) - aim) ** 2).mean())
            return out

    local415.SmallMatches = Mixed
