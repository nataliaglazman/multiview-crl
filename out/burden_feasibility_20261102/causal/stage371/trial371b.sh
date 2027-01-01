#!/bin/bash
# Stage 371, Part B's rehearsal: job371b.sh itself on Part A's made-up people, stopped once and continued.   bash trial371b.sh TRIAL   (TRIAL: a finished folder of trial371.sh)
# Changed on copies: the made-up files' checksums; forty studies a measure (world371.py), of which Part B takes twenty; six tasks at once.
set -uo pipefail
C=$(cd "$(dirname "$0")" && pwd) W=$1 D=out/burden_feasibility_20261102
cd "$W/checkout" || exit 1
rm -rf "$D/adni/stage371b"; cp "$C"/{refit371.py,second371b.py,job371b.sh,rules371b.md} "$D/stage371/"
sha() { sha256sum "$1" | cut -c1-12; }
grep '^check \$' "$D/stage371/job371.sh" | grep 'adni\|\$A\|stage371/' | while read -r _ p s; do sed -i "s|^check $p [0-9a-f]*$|check $p $s|" "$D/stage371/job371b.sh"; done
sed -i "s|^check \$A/stage371/result.json .*|check \$A/stage371/result.json $(sha "$D/adni/stage371/result.json")|; s/^run resamples 14/run resamples 6/; s/^run checks 9/run checks 6/" "$D/stage371/job371b.sh"
sed -i 's/^case "$1" in \*all371.py)/case "$1" in *all371.py|*refit371.py|*second371b.py)/' "$W/bin/python"
export PATH=$W/bin:$PATH O=$D/adni/stage371b PYTHONDONTWRITEBYTECODE=1
setsid bash "$D/stage371/job371b.sh" > "$W/b1.log" 2>&1 & p=$!
until [ "$(ls "$O/parts" 2> /dev/null | grep -c '^r')" -ge 6 ] || ! kill -0 $p 2> /dev/null; do sleep 1; done
kill -TERM -- "-$p"; sleep 3
echo "stopped with $(ls "$O/parts" | grep -c '^r') resamples; last line: $(tail -n 1 "$W/b1.log")"
(cd "$O/parts" && sha256sum *.npz && stat -c '%n %y' *.npz) > "$W/kept.txt"
time bash "$D/stage371/job371b.sh" > "$W/b2.log" 2>&1
cat "$W/b2.log"
(cd "$O/parts" && stat -c '%n %y' $(grep -o '^[a-z0-9_A-Z]*.npz ' "$W/kept.txt") | cmp - <(grep -v '^[0-9a-f]\{64\}' "$W/kept.txt")) && echo "the tasks done before the stop were kept, not run again"
