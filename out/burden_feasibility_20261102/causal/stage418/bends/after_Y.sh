#!/bin/bash
cd "$(dirname "$0")"; until [ -s back/share_measures.txt ]; do sleep 5; done; bash go_second.sh > watch_second.log 2>&1 < /dev/null
