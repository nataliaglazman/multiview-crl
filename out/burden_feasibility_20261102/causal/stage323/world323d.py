"""Made-up ADNI for part 4's test and rehearsal: part 3's (world323c.py) with part 3's own saved parts.   python world323d.py make ROOT"""
import multiprocessing
import sys
from unittest import mock

import world318 as X
import world323c as Y
import both304 as B


def part(job):
    """One part of the real script, in a process that holds the made-up tables."""
    import studies323

    out, h, c, chunk, adni = job
    flags = [y for f in B.FLAGS if f != "--adni" for y in (f, "none")]
    with mock.patch.object(sys, "argv", ["studies323.py", "part", str(out), "--how", h, "--code", c, "--chunk", chunk, "--measures", str(adni / "measures.json"), "--adni", str(adni), *flags]):
        studies323.main()


def parts(jobs, workers=8):
    with X.tables(), multiprocessing.get_context("fork").Pool(workers) as pool:
        pool.map(part, jobs, chunksize=1)


def make(root):
    import one323

    adni = Y.make(root)
    folder = adni / "stage323c" / "parts"
    folder.mkdir(parents=True)
    Y.parts([(script, folder / f"{one323.stem(s, h, c)}_{i.replace('/', 'of')}.npz", s, h, c, i, adni) for script, s, h, c, i in one323.PARTS])
    return adni


if __name__ == "__main__":
    print("MADE", make(sys.argv[2]))
