#!/bin/bash
# only waits for the job sent before and brings its group results back; sends nothing
set -uo pipefail
S=$(cd "$(dirname "$0")" && pwd); cd "$S" || exit 1
source "$S/../../stage368/resources.sh"
bash ../watch_jobs.sh stage418again.log
mkdir -p back
for f in again.txt again.json logs/again.log; do
    n=$(remote "grep -a -c -E '[0-9]{3}_S_[0-9]{3,5}' $R/adni/stage418moved/$f" < /dev/null)
    [ "$n" = 0 ] && scp -q -o BatchMode=yes "$HOST:$R/adni/stage418moved/$f" back/ < /dev/null || echo "not copied: $f"
done
cat back/again.txt
