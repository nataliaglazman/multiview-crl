"""Stage 418, attempt 31: the second task asks for the scan AS IT IS, before the training's random move; and its error at every save. Used by run31.py (simulated) and runl418.py (ADNI)."""
import json
from pathlib import Path

import local415
import numpy as np
import torch
import warm

SIZE = 32


def keep_clean(kept):
    """Every random move also keeps what went into it (rows: T1 scans, then FLAIR scans) and what came out; no draw changes."""
    move = warm.jitter

    def both(x, *rest, **more):
        out = move(x, *rest, **more)
        kept[:] = [x.detach(), out]
        return out

    warm.jitter = both


def still(base, kept, scans, every, last, run, alike=False, home=None):
    """scans: (T1, FLAIR) of the people outside training on whom the second task's error is described; alike: in batches of look-alikes by the present codes, else of random people. home: the same number of training people, for the same error; the task's line is kept at every save."""

    class Still(base):
        def aims(self, pair):
            code, n = local415.standard(pair), pair.shape[1]
            shown, self.shown = self.shown, [None, None]
            x, out = kept
            if len(x) != 2 * n or any(s is None or not torch.equal(s, out[v * n:(v + 1) * n]) for v, s in enumerate(shown)):
                raise SystemExit("REFUSED: the last move is not this batch's")
            return [((self.say[v](code[v]) - self.fly[v](x[v * n:(v + 1) * n].float())) ** 2).mean() for v in range(2)]

        def wanted(self, shown):
            """For the older printout: each code's own scan, unmoved."""
            return [self.fly[v](shown[v]) for v in range(2)]

        @torch.no_grad()
        def outside(self, pair, scans=scans):
            """The task's error on people outside training, scans as they are, codes standardised in batches of 32 as in training; over the spread of the targets there."""
            was, self.on = self.on, False
            answers = lambda x: torch.stack([net(y).flatten(1) for net, y in zip(self.nets, x)]).float()
            same = answers(self.shown)
            if not float((same - pair.detach()).abs().max()) <= .01 * float(pair.detach().abs().max()):
                raise SystemExit("REFUSED: the codes come out differently")
            code, aim = [], [[], []]
            for i in range(0, len(scans[0]), SIZE):
                x = [torch.from_numpy(y[i:i + SIZE]).to(pair.device).float()[:, None] for y in scans]
                code.append(answers(x))
                for v in range(2):
                    aim[v].append(self.fly[v](x[v]))
            code, aim, rng, got = torch.cat(code, 1), [torch.cat(a) for a in aim], np.random.default_rng(31), [[], []]
            n = code.shape[1]
            if alike:   # everybody with the 31 nearest, as the trainer's batches
                z = torch.cat([(c - c.mean(0)) / (c.std(0) + 1e-6) for c in code], 1)
                batches = list(torch.cdist(z, z).argsort(1)[:, :SIZE])
            else:
                orders = [torch.from_numpy(rng.permutation(n)).to(pair.device) for _ in range(10)]
                batches = [o[i:i + SIZE] for o in orders for i in range(0, n - SIZE + 1, SIZE)]
            for rows in batches:
                z = local415.standard(code[:, rows])
                for v in range(2):
                    got[v].append(float(((self.say[v](z[v]) - aim[v][rows]) ** 2).mean() / aim[v].var(0).mean()))
            self.on = was
            return [float(np.mean(g)) for g in got]

        def forward(self, pair):
            step = int(self.done)   # steps made so far: the networks and the line are those saved at this step
            save = step if step and step % every == 0 else last if step + 1 == last else None
            if save:
                file = Path(f"{run}.errors.json")
                seen = json.loads(file.read_text()) if file.exists() else {}
                seen[str(save)] = self.outside(pair)
                file.write_text(json.dumps(seen))
                torch.save({"step": save, "before the last update": save != step, "say": {k: v.cpu() for k, v in self.say.state_dict().items()}}, f"{run}.line_{save:05d}.pt")
                shown = list(self.shown)   # used again by the training step below
                if home is not None:
                    at = self.outside(pair, home)
                    self.shown = shown
                    print(f"second task on {len(home[0])} training people, step {save}: error T1 {at[0]:.4f} FLAIR {at[1]:.4f}", flush=True)
                total = {int(k): sum(v) for k, v in seen.items()}
                best = min(total, key=total.get)
                print(f"second task on {len(scans[0])} people outside, step {save}: error T1 {seen[str(save)][0]:.4f} FLAIR {seen[str(save)][1]:.4f}; lowest so far at step {best}", flush=True)
            return super().forward(pair)

    return Still
