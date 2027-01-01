#!/bin/bash
cd "$(dirname "$0")"; for i in $(seq 20); do bash go_second.sh > watch_second.log 2>&1 < /dev/null; grep -q "does not answer" watch_second.log || exit 0; sleep 60; done
