"""The contrastive network of seeds 3, 4 and 5 before any training, exported as export276.py does (described only).
  python untrained338.py OUT_DIR RUN_FOLDER ...     (folders <run>_untrained holding the run's report.json)"""
import sys
from pathlib import Path

import code_audit
import export276
import warm

if __name__ == "__main__":
    assert warm.__file__.endswith("/stage276/warm.py") and code_audit.warm is warm, warm.__file__
    code_audit.load_run = lambda run, device, trained=True: export276.load(run, device, False)
    import adni_width

    adni_width.export(Path(sys.argv[1]), sys.argv[2:])
