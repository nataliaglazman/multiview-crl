#!/bin/bash
cd "$(dirname "$0")" || exit 1; while pgrep -f "^bash go_second.sh" > /dev/null; do sleep 10; done
for i in $(seq 100); do bash go_scanner.sh > watch_scanner.log 2>&1 < /dev/null; grep -q "does not answer" watch_scanner.log || exit 0; sleep 180; done
