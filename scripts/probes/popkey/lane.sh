#!/bin/bash
# POPKEY step 1: rescore.py for the given folds, one after the other (a lane of 12 threads); waits for a PID first if given
WAIT=$1; shift
if [ -n "$WAIT" ] && [ "$WAIT" != "0" ]; then while kill -0 "$WAIT" 2>/dev/null; do sleep 10; done; fi
cd /root/wt-popkey || exit 1
for k in "$@"; do
  /root/Enveda-CASMI-2026/.venv/bin/python -I scripts/probes/popkey/rescore.py --fold $k --threads 12 > /root/Enveda-CASMI-2026/runs/probes/popkey/logs/rescore_f$k.log 2>&1
  echo "fold $k exit $?" >> /root/Enveda-CASMI-2026/runs/probes/popkey/logs/lanes.log
done
