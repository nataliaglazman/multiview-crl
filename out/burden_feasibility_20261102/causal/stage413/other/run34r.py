"""Rule 18: run34s.py that goes on from a saved step.   run34r.py LR CHECKPOINT BANK RUN cold STEPS EVERY ..."""
import sys

import torch

LR, START, plain, WARM = float(sys.argv[1]), sys.argv[2], torch.optim.AdamW, 500


def adamw(parameters, lr, **more):
    if lr != 1e-4 or more:
        raise SystemExit(f"REFUSED: the trainer's own rate is {lr}, {more}")
    here, saved = sys._getframe(1).f_locals, torch.load(START, map_location="cpu")
    weight = here["recon_w"]
    if weight is None or abs(weight - saved["recon"]["weight"]) > 1e-9:
        raise SystemExit(f"REFUSED: another weight, {weight} and {saved['recon']['weight']}")
    here["model"].load_state_dict(saved["model"]), here["pool"].load_state_dict(saved["pool"]), here["recon"].load_state_dict(saved["recon"]["decoders"])
    made, done = plain(parameters, lr=LR), [0]

    def rise(optimizer, *_):
        done[0] += 1
        for g in optimizer.param_groups:
            g["lr"] = LR * min(1.0, done[0] / WARM)

    made.register_step_pre_hook(rise)
    print("learning rate", LR, "from step", saved["step"], "of", START.split("/")[-2][-40:], flush=True)
    return made


torch.optim.AdamW = adamw
import run26  # noqa: E402

sys.exit(run26.train("none", "-", *sys.argv[3:]))
