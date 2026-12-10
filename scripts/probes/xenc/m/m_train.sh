#!/bin/bash
# XENC-M training driver (registration appendix R22-d / R22-e; m_train.py): one stage per launch (select | runs | folds), re-entrant
# (finished runs are skipped, unfinished ones resume after their last epoch). Records the code sha256 at launch, the pid, and on exit
# <stage>_EXIT (exit code) next to the trainer's own select.json / TRAIN_DONE / train_record.json.
#   cd /root/Enveda-CASMI-2026 && setsid nohup bash /root/wt-xenc/scripts/probes/xenc/m/m_train.sh select \
#       >> runs/probes/xenc/m/logs/train_driver.out 2>&1 < /dev/null &
#   ... m_train.sh folds            (after runs/probes/xenc/m/select/final_config.json)
#   ... m_train.sh runs --spec M-full+nomiss:0,M-full+nomiss:1      (the gate's fallback, when the main session asks for it)
cd /root/Enveda-CASMI-2026 || exit 1
R=runs/probes/xenc/m
S=/root/wt-xenc/scripts/probes/xenc
stage=${1:?stage: select | runs | folds}
shift
mkdir -p $R/logs $R/select $R/models
stamp=$(date -u +%Y%m%dT%H%M%SZ)
sha256sum $S/m/mc.py $S/m/m_feats.py $S/m/m_data.py $S/m/xenc_m.py $S/m/m_train.py $S/m/m_train.sh $S/m/m_kat.py \
  $S/xc.py $S/xenc_feats.py $S/xenc_train.py $S/xenc_pins.py $S/xenc_export.py $S/p2/x2_train.py $S/p2/x2c.py \
  > $R/logs/code_at_${stage}_launch.$stamp.sha256
echo "$(date -u +%FT%TZ) m_train.sh $stage driver pid $$ (args: $*; code $R/logs/code_at_${stage}_launch.$stamp.sha256)" >> $R/pids.txt
rm -f $R/${stage}_EXIT
XENC_THREADS=${XENC_THREADS:-8} .venv/bin/python -I -B $S/m/m_train.py $stage "$@" >> $R/logs/train_${stage}.log 2>&1 < /dev/null
rc=$?
echo "$(date -u +%FT%TZ) exit $rc" > $R/${stage}_EXIT
echo "$(date -u +%FT%TZ) m_train.sh $stage driver pid $$ exit $rc" >> $R/pids.txt
exit $rc
