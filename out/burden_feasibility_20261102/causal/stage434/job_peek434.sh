#!/bin/bash
cd "$(dirname "$0")/../../.." || exit 0
python out/burden_feasibility_20261102/stage434/peek434.py out/burden_feasibility_20261102/adni; echo JOB DONE; exit 0
