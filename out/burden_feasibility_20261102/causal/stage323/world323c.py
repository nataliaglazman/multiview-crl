"""Made-up ADNI for part 3's test and rehearsal: part 2's (world323b.py) with part 2's own saved parts.   python world323c.py make ROOT"""
import multiprocessing
import sys
from unittest import mock

import world318 as X
import world323b as Y
import both304 as B


def part(job):
    """One part of the real scripts, in a process that holds the made-up tables."""
    import codes323
    import ways323

    script, out, s, h, c, chunk, adni = job
    flags = [y for f in B.FLAGS if f != "--adni" for y in (f, "none")]
    numbers = ["--numbers", "0"] if script == "ways323" else []
    with mock.patch.object(sys, "argv", [script, "part", str(out), "--set", s, "--how", h, "--code", c, *numbers, "--chunk", chunk, "--measures", str(adni / "measures.json"), "--adni", str(adni), *flags]):
        {"ways323": ways323, "codes323": codes323}[script].main()


def parts(jobs, workers=6):
    with X.tables(), multiprocessing.get_context("fork").Pool(workers) as pool:
        pool.map(part, jobs, chunksize=1)


def make(root):
    import codes323

    adni = Y.make(root)
    folder = adni / "stage323b" / "parts"
    folder.mkdir(parents=True)
    parts([("codes323", folder / f"{s}_{h}_{c}_{i.replace('/', 'of')}.npz", s, h, c, i, adni) for s, h, c, i in codes323.PARTS])
    return adni


if __name__ == "__main__":
    print("MADE", make(sys.argv[2]))
