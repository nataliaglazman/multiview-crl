"""Stage 423's 2 mm scan set: stage 422's builder (build422.py), unchanged, from bank_n4_96 to bank_n4_96_aligned.   python build423.py build ADNI --once ... (as build422.py)"""
import argparse

import build422 as U

U.OLD, U.NEW = "bank_n4_96", "bank_n4_96_aligned"

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=("build",))
    p.add_argument("adni")
    for name in ("once", "aligned", "original", "labels", "out"):
        p.add_argument(f"--{name}", required=True)
    p.add_argument("--workers", type=int, default=30)
    U.build(p.parse_args())
