"""Rehearsal only: makes stage 328's parts in one process with forked workers, all but every 26th, with the options that the job itself uses (read from its text).
The job then finds them and makes the last 12 itself. Starting Python again for each of the 311 parts takes most of an hour on a busy PC.
  python fill328.py JOB.sh PROCS          (from the folder that holds out/, with the job's PYTHONPATH)"""
import contextlib
import io
import multiprocessing
import re
import sys
from pathlib import Path

import pairs328 as P

job, procs = Path(sys.argv[1]).read_text(), int(sys.argv[2])
D = "out/burden_feasibility_20261102"
A, O = f"{D}/adni", Path(D) / "adni/stage328"
flags = re.search(r'--chunk "\$4" \\\n(.*?)> "\$O/logs', job, re.S)[1].replace("\\\n", " ").replace("$D", D).replace("$A", A).replace('"', "").split()


def one(x):
    command, kind, how, chunk = x
    sys.argv = ["pairs328.py", command, str(O / "parts" / f"{command}_{kind}_{how}_{chunk.replace('/', 'of')}.npz"), "--kind", kind, "--how", how, "--chunk", chunk, *flags]
    with contextlib.redirect_stdout(io.StringIO()):
        P.main()


if __name__ == "__main__":
    assert "--adni" in flags and flags[flags.index("--adni") + 1] == A and not any("$" in x for x in flags), flags
    (O / "parts").mkdir(parents=True, exist_ok=True)
    todo = [x for i, x in enumerate(P.PARTS) if i % 26]
    with multiprocessing.get_context("fork").Pool(procs) as pool:
        for _ in pool.imap_unordered(one, todo, chunksize=2):
            pass
    print(len(todo), "of", len(P.PARTS), "parts made beforehand, with", len(flags) // 2, "options read from the job")
