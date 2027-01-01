"""Stage 404's rehearsal: tune353.py prep and tune404.py run as their jobs run them, on world353.py's made-up people, with its made-up table of measures in place of ADNI's.
   python world404.py driver SCRIPT ARGS...     (the wrapper adds --bank2 FOLDER where the job's command has none)
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "stage353"))
import world353 as Z  # noqa: E402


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
    T.DRAW, T.INTO, T.WANT = Z.DRAW, Z.INTO, {"people": Z.USABLE, "train": Z.N["train"]}
    if arguments[0] in ("run", "people"):  # the wrapper added --bank2 FOLDER for this driver alone
        arguments = arguments[:-2]
    sys.argv = [script, *arguments]
    if script.endswith("tune353.py"):
        T.prep(list(arguments[1:])) if arguments[0] == "prep" else sys.exit("only prep")
    else:
        sys.path.insert(0, str(Path(script).resolve().parent))
        import tune404 as U

        {"run": U.run, "people": T.people, "choose": lambda *r: U.choose(list(r))}[arguments[0]](*arguments[1:])


if __name__ == "__main__":
    driver(*sys.argv[2:])
