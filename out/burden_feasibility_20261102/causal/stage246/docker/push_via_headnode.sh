#!/bin/bash
# Push stage 246's preprocessing image to the lab registry through an SSH tunnel: the PC cannot reach aicregistry:5000,
# the head node can (an insecure registry). The tunnel listens on the PC's loopback only and is closed afterwards.
set -euo pipefail
cd "$(dirname "$0")"
ssh -o BatchMode=yes -o ExitOnForwardFailure=yes -N -L 127.0.0.1:5001:aicregistry:5000 aicheadnode &
tunnel=$!
trap 'kill $tunnel 2> /dev/null || true' EXIT
sleep 5
kill -0 $tunnel
docker tag aicregistry:5000/nglazman:preproc246 localhost:5001/nglazman:preproc246
docker push localhost:5001/nglazman:preproc246
docker rmi localhost:5001/nglazman:preproc246 > /dev/null
ssh -o BatchMode=yes aicheadnode 'curl -s --max-time 10 http://aicregistry:5000/v2/nglazman/tags/list'
echo
echo "$(date '+%F %T') push DONE"
