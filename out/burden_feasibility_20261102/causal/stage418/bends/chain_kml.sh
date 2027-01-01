#!/bin/bash
# K, M, L one after another, processor-only cluster jobs
cd "$(dirname "$0")"; for t in near loud grow; do bash go_$t.sh > watch_$t.log 2>&1 < /dev/null; done; echo "CHAIN ENDED"
