#!/bin/bash
# XENC P3a training driver (TUNE registration appendix R21): the 15 T1r fold matchers + 5 shuffled-label self-checks (p3a_train.py),
# re-entrant (finished runs are skipped, unfinished ones resume after their last epoch). Records the code sha256 at launch, the pid,
# and on exit TRAIN_EXIT (exit code) next to the trainer's own TRAIN_DONE / train_record.json.
#   cd /root/Enveda-CASMI-2026 && setsid nohup bash /root/wt-xenc/scripts/probes/xenc/p3/p3a_train.sh [extra p3a_train.py args] \
#       >> runs/probes/xenc/p3/t1r/logs/train_driver.out 2>&1 < /dev/null &
cd /root/Enveda-CASMI-2026 || exit 1
R=runs/probes/xenc/p3/t1r
S=/root/wt-xenc/scripts/probes/xenc
mkdir -p $R/logs $R/models
stamp=$(date -u +%Y%m%dT%H%M%SZ)
sha256sum $S/p3/p3a_train.py $S/p3/p3ac.py $S/xenc_t1r.py $S/xenc_train.py $S/xenc_feats.py $S/xc.py $S/xenc_pins.py $S/xenc_export.py \
  $S/p2/x2_train.py $S/p2/x2c.py > $R/logs/code_at_train_launch.$stamp.sha256
echo "$(date -u +%FT%TZ) p3a_train driver pid $$ (args: $*; code $R/logs/code_at_train_launch.$stamp.sha256)" >> $R/pids.txt
rm -f $R/models/TRAIN_EXIT
XENC_THREADS=${XENC_THREADS:-4} .venv/bin/python -I -B $S/p3/p3a_train.py "$@" >> $R/logs/train.log 2>&1 < /dev/null
rc=$?
echo "$(date -u +%FT%TZ) exit $rc" > $R/models/TRAIN_EXIT
echo "$(date -u +%FT%TZ) p3a_train driver pid $$ exit $rc" >> $R/pids.txt
exit $rc
