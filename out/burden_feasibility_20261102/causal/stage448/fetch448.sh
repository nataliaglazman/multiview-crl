#!/bin/bash
# Brings back group results only, after counting subject IDs in each file (0 needed).
cd "$(dirname "$0")" || exit 1
source ../stage368/resources.sh
mkdir -p back
for f in boxes patterns repeat whole again brain reading choice known places style real result why; do
    n=$(remote "[ -e $R/adni/stage448/$f.json ] && grep -a -c -E '[0-9]{3}_S_[0-9]{3,5}' $R/adni/stage448/$f.json" < /dev/null)
    [ "$n" = 0 ] && scp -q -o BatchMode=yes "$HOST:$R/adni/stage448/$f.json" back/ < /dev/null || echo "not copied: $f"
done
