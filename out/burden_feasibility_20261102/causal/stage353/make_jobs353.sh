#!/bin/bash
# Stage 353: writes the checksums of this stage's own code into its two job scripts (job_train353.sh, job_cpu353.sh), after an edit of that code.
cd "$(dirname "$0")" || exit 1
for j in job_train353.sh job_cpu353.sh; do
    for f in tune353.py whole353.py warm.py; do sed -i "s#stage353/$f:[0-9a-f_]\{12\}#stage353/$f:$(sha256sum $f | cut -c1-12)#" $j; done
    grep -o "stage353/[a-z0-9]*.py:[0-9a-f]*" $j | sed "s/^/$j /"
done
