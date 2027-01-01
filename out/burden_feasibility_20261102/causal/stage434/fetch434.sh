#!/bin/bash
# Brings back group results only, after counting subject IDs in each file (0 needed).
cd "$(dirname "$0")" || exit 1
source ../stage368/resources.sh
mkdir -p back
for f in result.json result.txt record.json people.json pilot.json repeat325.json again.json logs/{people,blocks,pilot,known,repeat325,real,result,again}.log; do
    n=$(remote "[ -e $R/adni/stage434/$f ] && grep -a -c -E '[0-9]{3}_S_[0-9]{3,5}' $R/adni/stage434/$f" < /dev/null)
    [ "$n" = 0 ] && scp -q -o BatchMode=yes "$HOST:$R/adni/stage434/$f" "back/$(basename "$f")" < /dev/null || echo "not copied: $f"
done
