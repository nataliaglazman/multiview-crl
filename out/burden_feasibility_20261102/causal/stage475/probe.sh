#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
source submit.sh
exec 9>launch.lock
flock -n 9
sha256sum --quiet -c probe.sha256
if [[ ! -s submitted.txt ]]; then
    remote "cd $R && test ! -e stage475 && test ! -e adni/stage475 && mkdir stage475 adni/stage475 && mkdir adni/stage475/logs"
    scp -q -o BatchMode=yes NOTES.md gradients475.py job_probe.sh probe.sha256 "$HOST:$R/stage475/"
fi
remote "cd $R && sha256sum --quiet -c stage462/deps.sha256 && cd stage475 && sha256sum --quiet -c probe.sha256"
submit475 probe "$GPU" job_probe.sh
