"""Stage 418, attempt 24 (rules: RULES_L9.md): attempt L's arm 2, but each code must say the OTHER scan's local detail: the T1 code the FLAIR scan's 256 loudest patterns, the FLAIR code the T1 scan's.
"mymove": worked out from the other scan moved with this network's own move. "itsmove": from the other scan exactly as the other network was shown it.
"shared": what a fixed straight line (shared418.py) guesses of the other scan's patterns from the patterns of the scan that this network was shown: the part of its own detail that tells something about the other scan.
Used in training only; the layers are no part of the code. They start at 0, so the term starts at about 1 + 1."""
import copy
import os

import local415
import torch
from torch import nn

WEIGHT = 4.0   # 4 x (1 + 1) = 8 at the start, against 2 ln 32 = 6.9 of the whole-brain match, which adds both directions


def cross(warm, kept):
    """Every random move also moves the swapped pair with the same moves (the row of a T1 scan now holds the same person's FLAIR scan); the random stream is copied, so that no draw changes."""
    move = warm.jitter

    def both(x, shift, degrees, rng, shared=False):
        same = copy.deepcopy(rng)
        out, half = move(x, shift, degrees, rng, shared), len(x) // 2
        kept[:] = [out, move(torch.cat([x[half:], x[:half]]), shift, degrees, same, shared)]
        return out

    warm.jitter = both


def switch_on(small, flies, kept=None, lines=None, people=None, say=print):
    """After this the trainer builds small matches that also hold the aim. small: weight of the small matches; flies: fly418.Fly of T1 and of FLAIR.
    kept: None, or the list that cross() fills ("mymove"); lines: None, or (matrix, offset) of T1 and of FLAIR ("shared"); neither: "itsmove".
    people: {name: (T1 scans, FLAIR scans)}, unmoved; every 2,500 steps the task's error on them is printed. Only looked at: nothing is drawn or trained."""
    per = flies[0].matrix.shape[1]

    class WithAim(local415.SmallMatches):
        def __init__(self, units, *rest):
            super().__init__(units, *rest)
            self.say, self.fly = nn.ModuleList(nn.Linear(units, per) for _ in range(2)), nn.ModuleList(flies)
            for layer in self.say:
                nn.init.zeros_(layer.weight), nn.init.zeros_(layer.bias)
            for v, (w, b) in enumerate(lines or ()):
                self.register_buffer(f"w{v}", torch.as_tensor(w)), self.register_buffer(f"b{v}", torch.as_tensor(b))
            self.parts, self.steps, self.shown = [0.0, 0.0, 0.0], 0, [None, None]
            self.register_buffer("done", torch.zeros((), dtype=torch.long))

        def watch(self, encoders):
            """Also keep what enters each network, in the pass that the trainer makes anyway."""
            super().watch(encoders)
            self.nets = tuple(encoders)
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
            if lines is not None:
                target = [self.fly[v](shown[v]) @ getattr(self, f"w{v}") + getattr(self, f"b{v}") for v in range(2)]
                return [((self.say[v](code[v]) - target[v]) ** 2).mean() for v in range(2)]
            other = [shown[1], shown[0]]   # the scan of the other type, as its own network was shown it
            if kept is not None:
                out, crossed = kept
                half = len(out) // 2
                if not all(torch.equal(shown[v], out[v * half:(v + 1) * half]) for v in range(2)):
                    raise SystemExit("REFUSED: the last move is not this batch's")
                other = [crossed[:half], crossed[half:]]
            return [((self.say[v](code[v]) - self.fly[1 - v](other[v])) ** 2).mean() for v in range(2)]

        def wanted(self, shown):
            """What each code must say of unmoved scans."""
            told = [self.fly[v](shown[v]) for v in range(2)]
            return [told[v] @ getattr(self, f"w{v}") + getattr(self, f"b{v}") for v in range(2)] if lines is not None else told[::-1]

        @torch.no_grad()
        def look(self, pair, size=32):
            """The task's error on unmoved scans, over the spread of its targets there: 1 = no better than their average."""
            device, was = pair.device, self.on
            self.on = False
            answers = lambda x: torch.stack([net(y).flatten(1) for net, y in zip(self.nets, x)]).float()
            same = answers(self.shown)
            if same.shape != pair.shape or not float((same - pair.detach()).abs().max()) <= .01 * float(pair.detach().abs().max()):
                say("second task on unmoved scans: not worked out, the codes come out differently", flush=True)
            else:
                for name, scans in (people or {}).items():
                    code, aim = [], [[], []]
                    for i in range(0, len(scans[0]), size):
                        x = [torch.from_numpy(y[i : i + size]).to(device).float()[:, None] for y in scans]
                        code.append(answers(x))
                        for kind, y in zip(aim, self.wanted(x)):
                            kind.append(y)
                    code = local415.standard(torch.cat(code, 1))
                    error = [float(((self.say[v](code[v]) - torch.cat(aim[v])) ** 2).mean() / torch.cat(aim[v]).var(0).mean()) for v in range(2)]
                    say(f"second task on unmoved scans, step {int(self.done)}, {len(scans[0])} {name}: error T1 {error[0]:.4f} FLAIR {error[1]:.4f}", flush=True)
            self.on = was

        def forward(self, pair):
            self.done += 1
            if int(self.done) % int(os.environ.get("S418_TASK_EVERY", 2500)) == 0:
                self.look(pair)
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
    what = "of the OTHER scan, guessed from its own by a fixed line" if lines is not None else "of the OTHER scan, moved " + ("as the other network sees it" if kept is None else "with this network's own move")
    say(f"aim of stage 418: {per} numbers a scan type, {what}, {flies[0].kind}, weight {WEIGHT}; small matches at weight {small}", flush=True)
