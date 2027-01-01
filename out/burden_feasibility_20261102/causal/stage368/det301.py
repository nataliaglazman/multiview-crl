"""Stage 301's test launcher (rules in causal/stage301/NOTES.md): runs a trainer under PyTorch's deterministic
algorithms, so two runs of one command can be compared exactly on the PC's GPU. The trainers set none themselves,
and on the RTX 3090 two runs of stage 296's E command differ from about step 50 without them.

  python det301.py TRAINER ARGS...
"""

import os
import runpy
import sys

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")  # cuBLAS needs it for deterministic results

import torch  # noqa: E402

torch.use_deterministic_algorithms(True)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False
trainer = sys.argv[1]
sys.argv = sys.argv[1:]
runpy.run_path(trainer, run_name="__main__")
