"""Stage 418, attempt G1 (rules: RULES_I.md): stage 415's network with 256 small matches, on changed scans.
  python run418.py train INPUT WEIGHT BANK RUN cold STEPS EVERY ...    this folder's warm.py (stage 415's, with --imix allowed) and local415.py (stage 415's, byte for byte) first on PYTHONPATH; S415_BOXES names the boxes
  python run418.py check REPORT LOG PARTNER_REPORT SEED STEPS EVERY OUT.json     the run is stage 415's but for its scans; writes its curves
  python run418.py export INPUT OUT_DIR RUN_FOLDER...                   stage 228's warm.py first on PYTHONPATH
INPUT: make418.py's folder, or "asis" for the scans as they are (then read as stage 415 reads them). Everything that asks for the scans' size or people reads BANK as before; only the values the network sees come from INPUT."""
import copy
import hashlib
import json
import math
import os
import re
import sys
from pathlib import Path

import numpy as np

TRAINER_SHA = "3474e2655ed6"   # stage 415's f08825ef319e, but --imix is allowed with this network (one condition taken out, as in stage 392)
MOVES = {"j1p5": ("1.5", "3", False), "j0": ("0", "0", False), "j1p5same": ("1.5", "3", True)}   # shift in voxels, turn in degrees, the same for T1 and FLAIR
HALF_RIGHT, LOOK_AT = .5, int(os.environ.get("S418_LOOK", 2000))


def input_bank(base, folder):
    """`base` (warm.Bank) that hands out the changed scans, kept on the device as brain voxels."""
    import torch

    folder = Path(folder)
    about = json.loads((folder / "about.json").read_text())

    class InputBank(base):
        held, channels, kind = {}, about["channels"], about["kind"]

        def __init__(self, root, split, t1key, n=None, residual=False, real=False):
            if residual or t1key != "t1":
                raise SystemExit("REFUSED: the changed scans have no residual and one T1")
            super().__init__(root, split, t1key, n, residual, real)
            ids = np.load(f"{root}/{split}_ids.npy", allow_pickle=True).astype(str)
            if hashlib.sha256("\n".join(ids).encode()).hexdigest() != about["ids"][split] or self.t1.shape[1:] != (about["edge"],) * 3:
                raise SystemExit(f"REFUSED: the changed scans hold other people than {split}")
            self.split = split

        def views(self, device):
            key = (self.split, str(device))
            if key not in self.held:
                self.held[key] = [(torch.from_numpy(np.load(folder / f"where_{v}.npy")).to(device), torch.from_numpy(np.load(folder / f"{self.split}_{v}.npy")).to(device)) for v in ("t1", "flair")]
            return self.held[key]

        def images(self, indices, device):
            rows = torch.as_tensor(np.asarray(indices), dtype=torch.long, device=device)
            x = torch.zeros(2 * len(rows), self.channels, about["edge"] ** 3, device=device)
            for v, (where, values) in enumerate(self.views(device)):
                x[v * len(rows):(v + 1) * len(rows)][:, :, where] = values[rows].float()
            return x.view(2 * len(rows), self.channels, *[about["edge"]] * 3)

    return InputBank


def named(run):
    """What a run's name says about its scans, its moves and the mixing of people."""
    found = re.search(r"_(lev|pla|raw)418(mix)?_small256w4_c512_20k_(j1p5same|j1p5|j0)_", Path(run).name)
    if not found:
        raise SystemExit(f"REFUSED: {run} is not a run of attempt G1")
    return found[1], MOVES[found[3]], bool(found[2])


def changed(base, folder, run):
    """The class that hands out this run's scans, and how many channels they have."""
    if (folder == "asis") != (named(run)[0] == "raw"):
        raise SystemExit(f"REFUSED: {run} is not named for {folder}")
    if folder != "asis":
        bank = input_bank(base, folder)
        if (named(run)[0] == "lev") != (bank.kind == "three levels turned up") or (named(run)[0] == "pla") != (bank.kind == "three levels"):
            raise SystemExit(f"REFUSED: {run} is not named for {bank.kind}")
        return bank, bank.channels, bank.kind
    import region305

    return region305.region_bank(base, np.ones((96,) * 3 if "S418_EDGE" not in os.environ else (int(os.environ["S418_EDGE"]),) * 3, bool)), 1, "as they are"


def wider(model, channels, seed):
    """Three channels: the first layer drawn new (torch's usual start), the same for both scan types; everything after it stays."""
    import torch
    from torch import nn

    old = model.encoder.net[0]
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(41800 + seed)
        model.encoder.net[0] = nn.Conv3d(channels, old.out_channels, old.kernel_size, old.stride, old.padding)
    model.encoder_v1 = copy.deepcopy(model.encoder)


def watched(say, run):
    """The trainer's print, which also ends a run that rule 5 stops."""
    def out(*words, **more):
        say(*words, **more)
        line = " ".join(map(str, words))
        found = re.match(rf"step +{LOOK_AT} val .*?top-1@32 ([0-9.]+)", line)
        why = "a loss is not finite" if re.match(r"step +\d+ .*\b(global|small|imix) (nan|-?inf)", line) else f"at step {LOOK_AT} the match among 32 is {found[1]}, below a half" if found and not float(found[1]) >= HALF_RIGHT else None
        if why:
            Path(f"{run}.stopped").write_text(why + "\n")
            raise SystemExit(f"RULE 5 STOPS THIS RUN: {why}")
    return out


def train(folder, weight, *arguments):
    import local415
    import warm

    have, run = hashlib.sha256(Path(warm.__file__).read_bytes()).hexdigest()[:12], Path(arguments[1])
    after = lambda flag: arguments[arguments.index(flag) + 1]
    if have != TRAINER_SHA or float(weight) != 4 or "--cut-residual" not in arguments or (after("--jitter"), after("--rotate"), "--shared-jitter" in arguments) != named(run)[1] or ("--imix" in arguments) != named(run)[2]:
        raise SystemExit(f"REFUSED: trainer {have}, run {run.name}, weight {weight}, or moves or mixing it is not named for")
    local415.WEIGHT = 4.0
    warm.Bank, channels, kind = changed(warm.Bank, folder, run)
    seed, cut = int(after("--seed")), warm.cut_residual_channel
    if channels > 1:
        def first_layer(model):
            cut(model)
            wider(model, channels, seed)
        warm.cut_residual_channel = first_layer
    warm.print = watched(print, run)
    if named(run)[2]:
        import mixed418

        mixed418.switch_on(warm)
    print(f"scans of stage 418: {kind}, {channels} channels, kept on the device; moves (voxels, degrees, same for both) {named(run)[1]}; people mixed {named(run)[2]}", flush=True)
    sys.argv = [warm.__file__, *arguments]
    return warm.main()


def losses(log):
    return {int(m[1]): (float(m[2]), float(m[3])) for m in re.finditer(r"^step +(\d+) (?:imix [0-9.eE+-]+ )?global ([0-9.eE+-]+) small ([0-9.eE+-]+)", Path(log).read_text(errors="replace"), re.M)}


def check(report, log, partner, seed, steps, every, out):
    steps, every = int(steps), int(every)
    mine, other = (json.loads(Path(f).read_text()) for f in (report, partner))
    a, b = mine["args"], other["args"]
    _, (shift, turn, same), mix = named(a["out"])
    want = {**b, "jitter": float(shift), "rotate": float(turn), "shared_jitter": same, "imix": mix}
    wrong = {k: (a.get(k), want.get(k)) for k in sorted(set(a) | set(want)) if k != "out" and str(a.get(k)) != str(want.get(k))}
    if wrong or a.get("small_matches") != "4.0" or str(a.get("seed")) != seed or "_small256w4_" not in b["out"]:
        sys.exit(f"the run differs from stage 415's in more than its scans, moves and mixing: {wrong}, seed {a.get('seed')}")
    if [r["step"] for r in mine["history"]] != list(range(0, steps + 1, every)):
        sys.exit("an evaluation is missing")
    row = lambda r: {"step": r["step"], "heldout_loss": r["heldout"]["heldout_loss"], "matched": r["heldout"]["top1"]["mean"], "matched, training people": r["heldout"]["train_top1"]["mean"], "effective_rank": r["heldout"]["effective_rank"], "small": r["small"]}
    curve, line = [row(r) for r in mine["history"]], losses(log)
    if not all(math.isfinite(r["heldout_loss"]) and math.isfinite(r["small"]["validation"]["loss"]) for r in curve) or steps not in line or not all(map(math.isfinite, line[steps])):
        sys.exit("a loss is missing or not finite")
    Path(out).write_text(json.dumps({"seed": int(seed), "curve": curve, "partner": [row(r) for r in other["history"]], "training": {"usual match": [line[50][0], line[steps][0]], "small matches": [line[50][1], line[steps][1]]}}, indent=1))
    print("; ".join(f"step {r['step']}: right in a small match {r['small']['validation']['right']:.3f} (training people {r['small']['training']['right']:.3f})" for r in curve))


def export(folder, out, *runs):
    import code_audit
    import export228
    import warm

    if not warm.__file__.endswith("/stage228/warm.py") or code_audit.warm is not warm:
        raise SystemExit(f"REFUSED: the export needs stage 228's warm.py, got {warm.__file__}")
    base, arm = warm.Bank, warm.ae_arm
    if len(runs) != 1 or not export228.is_ae(runs[0]):
        raise SystemExit("REFUSED: one run at a time, with the autoencoder's network")
    warm.Bank, channels, _ = changed(base, folder, runs[0])
    warm.ae_arm = lambda model, seed, _, edge, units: arm(model, seed, channels, edge, units)
    code_audit.load_run = export228.load
    import adni_width

    adni_width.export(Path(out), list(runs))


if __name__ == "__main__":
    what, *rest = sys.argv[1:]
    if what == "export":
        del sys.path[0]   # this folder: its warm.py is the trainer's; the export needs stage 228's, first on PYTHONPATH
    sys.exit({"train": train, "check": check, "export": export}[what](*rest))
