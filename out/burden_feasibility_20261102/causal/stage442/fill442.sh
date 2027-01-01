#!/bin/bash
# writes the checksums of this stage's files into job_train442.sh
cd "$(dirname "$0")" || exit 1
for f in RULES.md check442run.py whole442.py warm.py move442.py disturb442.py saved442.txt; do sed -i "s#stage442/$f:[0-9a-f]*#stage442/$f:$(sha256sum $f | cut -c1-12)#" job_train442.sh; done
grep -o "stage442/[a-zA-Z0-9.]*:[0-9a-f]*" job_train442.sh
