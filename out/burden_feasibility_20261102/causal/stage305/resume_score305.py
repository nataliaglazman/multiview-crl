"""Stage 305: score305.py's scoring step with each code's reads saved as they finish. Written 22 Dec, after the cluster had
restarted the scoring job twice before it could end (NOTES.md). score305.py is unchanged and so are its numbers: this only
splits core281.read_group by code and keeps every finished piece in ADNI/stage305/parts (on the cluster; R2 per measure and
resample, nothing per person). A piece is used again only if its code, people, labels, reader and scorer are the same.

    python resume_score305.py score OUT.json ADNI --anchors CSV --freesurfer CSV --manifest CSV
"""

import hashlib
import os
import pickle
import sys
from pathlib import Path

import numpy as np

import core281 as C
import score288 as W
import score305 as P


def digest(*parts):
    h = hashlib.sha256()
    for x in parts:
        h.update(np.ascontiguousarray(x).tobytes() if isinstance(x, np.ndarray) else repr(x).encode())
    return h.hexdigest()


def install(folder):
    """Name the readers as they are made, read one code at a time, and keep each code's reads, the memorisation and the agreement."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    read, make_k, make_blocks = C.read_group, C.predict_k, P.predict_blocks
    scorer = hashlib.sha256(Path(P.__file__).read_bytes()).hexdigest()

    def piece(name, key, make):
        """make()'s result, from its file if that was made from the same inputs; else made now and saved whole."""
        path = folder / f"{name}.pkl"
        try:
            old = pickle.loads(path.read_bytes())
        except Exception:  # not there yet, or not whole: made again
            old = {}
        if old.get("key") == key:
            print(f"  {name}: done before", flush=True)
            return old["result"]
        result = make()
        new = folder / f"{name}.{os.uname().nodename}.new"  # a name per pod, in case an old one is still ending
        new.write_bytes(pickle.dumps({"key": key, "result": result}))
        os.replace(new, path)
        print(f"  {name}: done now", flush=True)
        return result

    def kept(name, measure):
        def f(arrays, n_train):
            key = digest(name, scorer, n_train, *(x for k in sorted(arrays) for x in (k, *arrays[k])))
            return piece(name, key, lambda: measure(arrays, n_train))
        return f

    def named(predict, reader):
        predict.reader = reader
        return predict

    def read_group(reps, rows, n_train, y, predict, labels, boot_seed):
        rows = np.asarray(rows, dtype=int)
        labels_read = np.round(y / (np.std(y, axis=0) + 1e-12), 3) + 0.0  # rounded: another node may differ in the last bits
        same = digest(predict.reader, scorer, rows, n_train, boot_seed, labels_read)
        out = {}
        for label in labels:
            key = digest(same, label, *(np.asarray(C.bank_rows(reps[label], v))[rows] for v in range(len(C.VIEWS))))

            def one():
                P.BLOCK_SHARE.pop(label, None)
                return read(reps, rows, n_train, y, predict, labels=[label], boot_seed=boot_seed), P.BLOCK_SHARE.get(label)

            got, share = piece(f"{predict.reader}_{label}", key, one)
            if share is not None:
                P.BLOCK_SHARE[label] = share
            for k, v in got.items():
                if isinstance(v, dict):
                    out.setdefault(k, {}).update(v)
                elif out.setdefault(k, v) != v:
                    raise ValueError(f"{label}: {k} is {v}, not {out[k]}")
        return out

    C.predict_k = lambda grid: named(make_k(grid), grid)
    P.predict_blocks = lambda *a: named(make_blocks(*a), "blocks")
    C.read_group = read_group
    W.memorised, W.agreement = kept("memorised", W.memorised), kept("agreement", W.agreement)


if __name__ == "__main__":
    if sys.argv[1] != "score":
        raise SystemExit("only score305.py's score step")
    install(Path(sys.argv[3]) / "stage305" / "parts")
    P.main()
