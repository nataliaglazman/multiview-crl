#!/bin/bash
# New eighths. The full-weight endpoint already exists in stage 462.
set -euo pipefail
cd "$(dirname "$0")"
source submit.sh
exec 9>launch.lock
flock -n 9
sha256sum --quiet -c probe.sha256
sha256sum --quiet -c train.sha256
grep -qxF burden-s475-probe submitted.txt
if ! grep -q 'burden-s475-x' submitted.txt; then
    scp -q -o BatchMode=yes train475.py job_train.sh train.sha256 "$HOST:$R/stage475/"
fi
remote "cd $R && sha256sum --quiet -c stage462/deps.sha256 && (cd stage462 && sha256sum --quiet -c train.sha256) && (cd stage475 && sha256sum --quiet -c probe.sha256 && sha256sum --quiet -c train.sha256) && cd $REPO && for s in 42 1 2; do sha256sum --quiet -c $D/adni/stage462/DONE_auto_s\$s || exit 1; done"
for x in 4 2 1 0; do
    for s in 42 1 2; do
        submit475 x$x-s$s "$GPU" "job_train.sh $x $s"
    done
done
