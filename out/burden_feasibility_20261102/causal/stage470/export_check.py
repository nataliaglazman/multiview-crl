import sys,json
from pathlib import Path
import numpy as np

def exported(file, steps):
    with np.load(file) as z:
        m = json.loads(str(z["meta"]))
        if m["step"] != int(steps) or not m["run"].startswith(Path(file).stem):
            raise ValueError("wrong export")
        for split in ("train", "val", "test"):
            x = z["code_" + split]
            if x.shape[0] != 2 or x.shape[2] != 512 or not np.isfinite(x).all():
                raise ValueError("wrong code")
    print("EXPORT PASSES")


if __name__ == "__main__":
    exported(*sys.argv[1:])
