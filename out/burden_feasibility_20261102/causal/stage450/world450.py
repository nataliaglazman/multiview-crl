"""Stage 450's rehearsals: this stage's programs run as the jobs run them, with the made-up scans' numbers of people and steps.   python world450.py SCRIPT ARGS..."""
import runpy
import sys
from pathlib import Path

script = sys.argv[1]
sys.argv = sys.argv[1:]
sys.path.insert(0, str(Path(script).resolve().parent))
if script.endswith("check450.py"):
    import check450 as C

    C.TRAIN, C.NEW, C.HALF = 150, 68, .999
    {"run": C.run, "people": C.people}[sys.argv[1]](*sys.argv[2:])
elif script.endswith("style450.py"):
    import style450 as S

    S.KINDS = {k: (run, 100, f) for k, (run, _, f) in S.KINDS.items()}
    S.main()
elif script.endswith("read450.py"):  # the reading trial: made-up tables, 430 people
    import both304 as B
    import world384r as Z

    B.table = Z.table
    runpy.run_path(script, run_name="__main__")
