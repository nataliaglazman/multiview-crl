#!/bin/bash
cd "$(dirname "$0")"; for i in $(seq 200); do sleep 180; bash go_second.sh > watch_second.log 2>&1 < /dev/null; grep -q "does not answer" watch_second.log || exit 0; done
