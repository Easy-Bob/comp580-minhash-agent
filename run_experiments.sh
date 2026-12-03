#!/bin/sh
# Every chosen dataset under the four configs, for one repeat; then the plots.
#
#   ./run_experiments.sh 0        # repeat 0 (results/<dataset>/<config>/run0.jsonl)
#   ./run_experiments.sh 1 2      # repeat 1, 2 runs at a time (default 4: one dataset's configs)
#
# Optional settings (environment): DATASETS and CONFIGS narrow the run, KEYFILE exports another key
# file first (the free-tier key), RUNARGS go on to run.py. The free tier, for example:
#   KEYFILE=~/.config/spartacus/env-free DATASETS="logs code" \
#     RUNARGS="--tier free --min-interval 22 --wait-quota" ./run_experiments.sh 0
#
# The four configs of a dataset run side by side, so they share the same API conditions.
# Runs resume: one stopped by the provider (credits, daily quota) continues where it stopped
# when the script is started again.
set -e
cd "$(dirname "$0")"
RUN=${1:-0}
JOBS=${2:-4}
DATASETS=${DATASETS:-"tickets docs citations hosts configs code revisions logs"}  # the 8 cheapest of 10
CONFIGS=${CONFIGS:-"baseline task content both"}
if [ -n "$KEYFILE" ]; then set -a; . "$KEYFILE"; set +a; fi
mkdir -p logs
for d in $DATASETS; do
  for c in $CONFIGS; do
    echo "$d $c"
  done
done | xargs -P "$JOBS" -n 2 sh -c \
  '.venv/bin/python run.py --dataset "$0" --config "$1" --run '"$RUN"' --resume '"$RUNARGS"' >> "logs/$0-$1-run'"$RUN"'.log" 2>&1 && echo "done $0 $1"'
.venv/bin/python analysis/plots.py
