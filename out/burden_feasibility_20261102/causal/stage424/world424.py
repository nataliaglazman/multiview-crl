"""Stage 424's rehearsal on made-up people: world353.py's, with 340 training people so that a batch of 256 can be drawn, and its made-up table of measures in place of ADNI's.
   python world424.py bank FOLDER
   python world424.py driver SCRIPT ARGS...     SCRIPT: tune353.py, tune404.py or tune424.py, run as the jobs run it (the wrapper adds --bank2 FOLDER where the job's command has none)"""
import importlib
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "stage353"))
import world353 as Z  # noqa: E402

Z.N = {"train": 340, "val": 34, "test": 34}


def driver(script, *arguments):
    import both304 as B
    import tune353 as T

    folder, measures = Path(arguments[arguments.index("--bank2") + 1]), json.loads((Path(B.__file__).parent / "measures.json").read_text())
    latent, names = json.loads((folder / "latent.json").read_text()), [x["name"] for x in measures["measures"]]
    mix = np.random.default_rng(1).standard_normal((20, len(names)))

    def table(name, ids, _a):
        everyone = np.concatenate(ids)
        rows = np.array([i for i, p in enumerate(everyone) if int(p[4:]) < Z.USABLE or int(p[4:]) >= Z.N["train"]])
        y = np.array([latent[p] for p in everyone[rows]]) @ mix
        return names, rows, y + 0.5 * np.array([np.random.default_rng(int(p[4:])).standard_normal(len(names)) for p in everyone[rows]]), None, 0

    B.table = table
    T.DRAW, T.INTO, T.WANT, T.HALF = Z.DRAW, Z.INTO, {"people": Z.USABLE, "train": Z.N["train"]}, 0.95
    if arguments[0] in ("run", "people"):  # the wrapper added --bank2 FOLDER for this driver alone
        arguments = arguments[:-2]
    sys.argv = [script, *arguments]
    sys.path.insert(0, str(Path(script).resolve().parent))
    U = T if script.endswith("tune353.py") else importlib.import_module(Path(script).stem)
    U.HALF = 0.95  # a short run's loss does not always halve; check_mock424.py tries the gate as written
    {"prep": lambda *r: T.prep(list(r)), "run": U.run, "people": T.people, "choose": lambda *r: U.choose(list(r))}[arguments[0]](*arguments[1:])


if __name__ == "__main__":
    Z.bank(sys.argv[2]) if sys.argv[1] == "bank" else driver(*sys.argv[2:])
