"""resume_score305.py against score305.py on test_score305's made-up world (two sides and two folds: every path, less time).
Each part is a process of its own; run them side by side with the same number of threads.

    python test_resume305.py plain OUT.json      score305.py's own report
    python test_resume305.py resumed OUT.json    the same, stopped four times on the way; then one code is changed
    python test_resume305.py world FOLDER        the made-up ADNI folder, for mock_score305.sh
    python test_resume305.py driver SCRIPT ...   SCRIPT run as the job runs it, with the made-up tables in place of ADNI's
"""
import contextlib
import runpy
import shutil
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np

import test_score305 as T
import adni_anchors as A
import code_to_code as CC
import core281 as C
import score288 as W

P = T.P
P.SIDES = (P.ER, P.RS)
READS = 4 + 2 * 6  # old: R_stop's three codes and the image; wide and blocks: all six


@contextlib.contextmanager
def tables():
    """The made-up codes in a folder, with the made-up tables in place of ADNI's: (adni, score()'s arguments)."""
    with tempfile.TemporaryDirectory() as tmp:
        adni, scores, table = T.world(tmp, True)
        everyone, folds = np.concatenate(list(T.IDS.values())), CC.fold_list
        with mock.patch.object(P, "BOX_K", 64), mock.patch.object(A, "image_scores", lambda bank: scores), \
                mock.patch.object(A, "load_anchors", lambda *a, **k: ({s: 0 for s in everyone}, set(everyone), None)), \
                mock.patch.object(CC, "fold_list", lambda n: folds(n, 2)), \
                mock.patch("shared_measures.raw_measures", lambda *a: ({}, [], {})), mock.patch("own_parts.table", lambda *a: table):
            yield adni, SimpleNamespace(adni=str(adni), bank="made up", anchors=None, freesurfer=None, manifest=None)


def plain(out):
    with tables() as (adni, args):
        P.join(adni)
        P.score(out, args)


def resumed(out):
    import resume_score305 as R

    with tables() as (adni, args):
        P.join(adni)
        read, agree, done, limit = C.read_group, W.agreement, [], {"reads": 0, "agree": False}

        def counted(*a, **k):
            if len(done) == limit["reads"]:
                raise KeyboardInterrupt
            done.append(k["labels"][0])
            return read(*a, **k)

        def last_step(*a):
            if not limit["agree"]:
                raise KeyboardInterrupt
            return agree(*a)

        C.read_group, W.agreement, saved = counted, last_step, adni / "stage305" / "parts"
        R.install(saved)
        for reads, last in ((3, False), (7, False), (13, False), (10**6, False), (10**6, True)):  # in each reader, then before the last step
            limit.update(reads=reads, agree=last)
            P.BLOCK_SHARE.clear()
            try:
                P.score(out, args)
                assert last, "not stopped"
            except KeyboardInterrupt:
                print(f"stopped after {len(done)} reads", flush=True)
            if reads == 3:
                (saved / "old_image.pkl").write_bytes(b"cut short")  # a piece that is not whole is made again
        assert len(done) == READS, f"{len(done)} reads, wanted each of {READS} once"
        assert len(list(saved.glob("*.pkl"))) == READS + 2 and not list(saved.glob("*.new"))
        shutil.copy(out, f"{out}.kept")
        path = adni / "stage305/joined/R512_s1.npz"
        x = dict(np.load(path))
        np.savez(path, **{**x, "code_train": x["code_train"] + 1e-3 * (np.arange(300)[None, :, None] % 7)})
        done.clear()
        limit["agree"] = False
        with contextlib.suppress(KeyboardInterrupt):
            P.score(f"{out}.changed", args)
        assert done == ["R512_s1"] * 2, done
        shutil.move(f"{out}.kept", out)
    print("RESUMED: every code read once over five starts; a changed code, and only that one, is read again")


if __name__ == "__main__":
    what, rest = sys.argv[1], sys.argv[2:]
    if what == "world":
        T.world(rest[0], True)
    elif what == "driver":
        sys.argv = rest
        with tables():
            runpy.run_path(rest[0], run_name="__main__")
    else:
        {"plain": plain, "resumed": resumed}[what](rest[0])
