#!/bin/bash
# The training image's entry point. Trains in /tmp, then copies population.pkl and
# train.log to /results/$RUN_NAME, the shared results volume (slow to write over NFS,
# so nothing is written there until the end). Settings come from CONNECT4_* variables.
set -uo pipefail
work=/tmp/run
out=/results/${RUN_NAME:?}
mkdir -p "$work" "$out"
cd "$work"

python /app/main.py 2>&1 | tee train.log
status=$?
echo "exit status $status" >> train.log
cp train.log "$out/"
[ -f population.pkl ] && cp population.pkl "$out/"
exit $status
