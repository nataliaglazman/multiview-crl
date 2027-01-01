#!/bin/bash
# The three rehearsals of stage 466, one after the other; the first goes on from its finished pieces.
cd "$(dirname "$0")" || exit 1
T=/data/natalia/stage466_trial
RESUME=1 SPOIL=1 J=5 bash trial466.sh $T/adds adds > trial_adds.log 2>&1
for w in nothing kinds; do J=6 bash trial466.sh $T/$w $w > trial_$w.log 2>&1; done
