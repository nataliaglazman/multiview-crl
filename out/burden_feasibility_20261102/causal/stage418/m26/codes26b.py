"""score26b.py codes, with stage 267's warm.py loaded first (wide413 puts another folder in front)."""
import runpy
import sys
from pathlib import Path

H = Path(__file__).resolve().parent
sys.path.insert(0, str(H.parents[1] / "stage267"))
import warm  # noqa: E402,F401

sys.argv = [str(H / "score26b.py"), "codes"]
runpy.run_path(sys.argv[0], run_name="__main__")
