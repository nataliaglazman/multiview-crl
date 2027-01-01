#!/bin/bash
cd "$(dirname "$0")"; for t in loud grow; do bash go_$t.sh > watch_$t.log 2>&1 < /dev/null; done; echo "CHAIN ENDED"
