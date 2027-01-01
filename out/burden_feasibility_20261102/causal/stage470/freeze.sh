#!/bin/bash
set -eu
W=${1:-/tmp/s470_trial}
(cd "$W/checkout/out/burden_feasibility_20261102" && sha256sum stage464/{warm,whole464,local464}.py stage427/{warm,local427}.py stage276/{warm,export276}.py stage415/local415.py stage90/adni_width.py reference/flags.txt) > deps.sha256
sha256sum NOTES.md build.py train470.py check.py export_check.py job.sh deps.sha256 > train.sha256
