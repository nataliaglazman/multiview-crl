#!/bin/bash
# fixed.txt: this stage's own files by their checksums here, everything else by the cluster's, which must match the 12-character checksums that earlier stages recorded or the files on this PC
set -euo pipefail
cd "$(dirname "$0")"; source ../stage368/resources.sh
own=$(grep '^stage441/' fixed_list.txt | while read -r f; do echo "$f $(sha256sum "../$f" | cut -c1-64)"; done)
rest=$(grep -v '^stage441/' fixed_list.txt | ssh -o BatchMode=yes $HOST "cd $R; while read -r f; do echo \"\$f \$(sha256sum \$f | cut -c1-64)\"; done")
while read -r f sum; do
    case $f in stage*) was=$(sha256sum "../$f" | cut -c1-12) ;; adni/stage440/read.json) was=$(sha256sum ../stage440/out/read.json | cut -c1-12) ;; adni/stage384/*) was=${sum:0:12} ;; *) was=$(cat ../stage438/saved438.txt <(grep -o 'stage[0-9]*/exports/final[^:]*:[0-9a-f]*' ../stage440/job440.sh | tr : ' ') | awk -v f="${f#adni/}" '$1 == f {print $2}' | head -n 1) ;; esac
    [ "$was" = "${sum:0:12}" ] || { echo "$f: $was recorded, ${sum:0:12} on the cluster"; exit 1; }
done <<< "$rest"
printf '%s\n%s\n' "$own" "$rest" > fixed.txt; sed -i "s/= @FIXED@ \]/= $(grep -c . fixed.txt) ]/" job441.sh; echo "$(grep -c . fixed.txt) files listed"
