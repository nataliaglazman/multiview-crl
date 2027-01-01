"""Exit 0 if FILE holds finite 512-unit codes of step STEP.   python good423.py FILE STEP"""
import json
import sys

import numpy as np

d = np.load(sys.argv[1])
ok = json.loads(str(d["meta"]))["step"] == int(sys.argv[2]) and d["code_train"].shape[2] == 512 and all(np.isfinite(d[f"code_{s}"]).all() for s in ("train", "val", "test"))
sys.exit(not ok)
