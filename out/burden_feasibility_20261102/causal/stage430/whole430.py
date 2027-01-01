"""Stage 430: stage 415's training with one of this stage's settings.   python whole430.py train SETTING BANK RUN cold STEPS EVERY ...
Path: stage430, stage415 (its warm.py is the trainer, unchanged), then stages 333 and 305; S430_BOXES names boxes430.npz. The setting stands in the run's name, so a stopped run cannot go on as another."""
import re
import sys
from pathlib import Path


def train(setting, *arguments):
    import local415
    import local430
    import whole333 as W
    import whole415

    found = re.findall(r"_small([0-9a-z]+)w4_", Path(arguments[1]).name)
    if found != [setting] or setting not in local430.BOXES:
        raise SystemExit(f"REFUSED: {arguments[1]} is not named for setting {setting}")
    local430.SETTING, local415.WEIGHT, local415.prepare = setting, 4.0, local430.prepare
    W.TRAINER_SHA = whole415.TRAINER_SHA
    return W.train(list(arguments))


if __name__ == "__main__":
    assert sys.argv[1] == "train"
    sys.exit(train(*sys.argv[2:]))
