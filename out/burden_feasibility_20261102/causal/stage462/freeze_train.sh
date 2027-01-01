#!/bin/bash
set -eu
W=${1:-/tmp/s462_trial}
(cd "$W/checkout/out/burden_feasibility_20261102" && sha256sum stage420/{warm,local420,whole420}.py stage415/local415.py stage333/whole333.py stage305/region305.py stage301/{run_resumable.sh,resume301.py} stage228/{warm,export228}.py stage90/adni_width.py reference/flags.txt) > deps.sha256
sha256sum NOTES.md train462.py check.py job_train.sh deps.sha256 > train.sha256
