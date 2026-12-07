#!/bin/bash
# TUNE-1206 finals of MLP-star and / or GNN-star (registration runs/probes/tune1206/registration.md section 3 S_g6: the star replaces
# its family's columns, so its final model replaces the production final; design tune_1206_per_model.md 4.1 item 2 "final 用全部结构、
# 固定轮数"; appendix C = this path's record). Branch tune1206folds, /root/wt-tune3; shared code t3lib.sh (pinned), checks t3_check.py.
#   MLP-star final = the arm's fold-0 command with "--fold 0 " -> "--fold -1 " + --all-structures (the fold-0 share string of MS1 ->
#     --pin-lib-shares: the final's own training-row shares); the wave-2 trainer; last epoch (EMA arm MC: ema.pt).
#   GNN-star final = the arm's continuation recipe from the L24 final (--init runs/fwd_20261203T182200Z: config fold -1, 24 epochs,
#     dev-selected best.pt; its --init keys incl. m1_run runs/m1_20261008T190411Z are inherited) + --all-structures (GC3: pinned shares),
#     via train_wrap_t2.py; last epoch (EMA arm GC2: ema.pt).
# Gate first (review item 9, appendix R5-5): each given family's fresh-fold gate reading runs/probes/tune1206/stoploss_<family>.json
# must exist and be the formal reading (mode "real", strict registration check) of this very arm by the pinned reader, with pass
# true; otherwise the driver refuses (FINAL_END "FAIL gate: ...", nothing trained).
# Each final: train -> t3_check.py run (config = the recipe with fold -1 / the L24-final init + all_structures, vocabulary = the
# production final's 1c8bebcc..., no dev set, history, rows 1,858,164 / 264,772 structures / dev 0 for both families) -> tune_ckpt.py
# final into finals/<arm>/w/final/ -> last.pt deleted -> t3_check.py final-record -> finals/<arm>/w/final/provenance_final.json
# (trainer and wrapper sha, command, run, last epoch, weights / vocabulary / config sha, init, rows, shares; the m1_run against the
# production final's with the rows / vocabulary evidence; report only: the last-epoch train NLL against the arm's folds 1-4). Not
# scored here.
# GPU, room, gates (NNRREG, S_g5 build), priority file ("TUNE1206F PID <pid> ..."), lock (not opened before 12-07 09:00 AZ),
# resumability: as tune_folds.sh (same library); the two finals may train at once (at most one per family). End markers
# finals/<arm>/END and runs/probes/tune1206/FINAL_END ("DONE <UTC> mlp=<arm|-> gnn=<arm|->" or "FAIL ...").
#   cd /root/Enveda-CASMI-2026 && setsid nohup bash /root/wt-tune3/scripts/probes/tune1206/tune_final.sh --mlp <arm> --gnn <arm> \
#       > runs/probes/tune1206/finals/driver.out 2>&1 < /dev/null &
#   bash tune_final.sh --mlp A --gnn B --check
#   bash tune_final.sh --smoke --mlp MS1 --gnn GC1      # --max-steps 100 each, one at a time (config and rows checked); no NNRREG
#                                                       # gate; output runs/probes/tune1206/finals_smoke/
set -u
LIB=/root/wt-tune3/scripts/probes/tune1206/t3lib.sh; PIN_LIB=704b18cb073bc8eed684bedd3f420e80f0329639a3de92c072ff0025fe000b36
[ "$(sha256sum $LIB | cut -d' ' -f1)" = "$PIN_LIB" ] || { echo "t3lib.sh is not the pinned $PIN_LIB" >&2; exit 2; }
DRV_NAME=tune_final.sh
. $LIB
PIN_CHK=10b53898803b305ec25332a7138aacd1426564cffef1d3defad3305200f748bc
PIN_RD=305802504d5e04f01a21b665ac8d94665886c30cb01952096205764c6ab7bd6f
MLPA=""; GNNA=""; MODE=run
while [ $# -gt 0 ]; do
  case "$1" in
    --mlp) MLPA=${2:-}; shift 2 ;;
    --gnn) GNNA=${2:-}; shift 2 ;;
    --check) MODE=check; shift ;;
    --smoke) MODE=smoke; shift ;;
    *) echo "usage: tune_final.sh [--mlp ARM] [--gnn ARM] [--check | --smoke]" >&2; exit 2 ;;
  esac
done
[ -n "$MLPA$GNNA" ] || { echo "give --mlp and / or --gnn" >&2; exit 2; }
[ -z "$MLPA" ] || [[ " $MLP_ARMS " == *" $MLPA "* ]] || { echo "--mlp $MLPA: not one of $MLP_ARMS" >&2; exit 2; }
[ -z "$GNNA" ] || [[ " $GNN_ARMS " == *" $GNNA "* ]] || { echo "--gnn $GNNA: not one of $GNN_ARMS" >&2; exit 2; }
SMOKE=0; NO_NNR_GATE=0; EXTRA_TRAIN_mlp=""; EXTRA_TRAIN_gnn=""; CHECK_FLAGS="--final"; PROBE_FLAGS=""
MAX_TRAIN=2; MAX_MLP=1; MAX_GNN=1; SERIAL=0; FINAL_MODE=1
ROOT=$T/finals; END=$T/FINAL_END
if [ $MODE = smoke ]; then
  SMOKE=1; NO_NNR_GATE=1; ROOT=$T/finals_smoke; END=$ROOT/SMOKE_END
  EXTRA_TRAIN_mlp="--max-steps 100"; EXTRA_TRAIN_gnn="--max-steps 100"; CHECK_FLAGS="--final --smoke"; MAX_TRAIN=1; SERIAL=1
fi
JOBS=""; [ -n "$MLPA" ] && JOBS="$MLPA:final"; [ -n "$GNNA" ] && JOBS="$JOBS $GNNA:final"
all_problems() {
  local p a
  p=$(pin_problems)
  for a in $MLPA $GNNA; do p="$p$(cmd_problems $a)"; done
  [ -n "$GNNA" ] && p="$p$(init_problems final)"
  echo "$p"
}
gate_problems() {   # review item 9: each family's fresh-fold gate reading = the formal reading of this arm by the pinned reader, pass true
  local p="" f a
  for f in mlp gnn; do
    if [ $f = mlp ]; then a=$MLPA; else a=$GNNA; fi
    [ -n "$a" ] || continue
    p="$p$($PY -c '
import json, sys
path, fam, arm, rd = sys.argv[1:5]
try:
    d = json.load(open(path, encoding="utf-8"))
except (OSError, ValueError) as e:
    print(f" {fam}:no-readable-reading({path}: {type(e).__name__})"); sys.exit()
bad = [k for k, ok in (("mode", d.get("mode") == "real"), ("family", d.get("family") == fam), ("arm", d.get("arm") == arm),
                       ("new_model", str(d.get("new_model", "")).startswith(f"folds/{arm}/")),
                       ("strict", (d.get("registration") or {}).get("strict") is True), ("reader", d.get("reader_sha256") == rd),
                       ("line", (d.get("line") or {}).get("pass") is True), ("pass", d.get("pass") is True)) if not ok]
if bad:
    print(" %s:reading-%s-not-a-pass-of-%s(%s)" % (fam, path, arm, ",".join(bad)))
' $T/stoploss_$f.json $f $a $PIN_RD 2>&1 | tr '\n' ' ')"
  done
  echo "$p"
}
if [ $MODE = check ]; then
  for a in $MLPA $GNNA; do echo "$a (${KIND[$a]}, ${EP[$a]} epochs, reads EMA ${READS_EMA[$a]}): fold 0 = ${CMD[$a]}"; echo "  final: $(final_cmd $a)"; done
  echo "jobs: $JOBS; at most $MAX_TRAIN trainings (one per family); output $ROOT; end $END"
  g=$(gate_problems); echo "gate readings: ${g:-pass}"
  p=$(all_problems); echo "pins: ${p:-all ok}"; [ -z "$p$g" ]; exit $?
fi
mkdir -p $ROOT
L=$ROOT/driver.log
cd $R || exit 1
if [ -f $ROOT/driver.pid ]; then o=$(cat $ROOT/driver.pid); if [ "$o" != $$ ] && alive_cmd $o tune_final.sh; then echo "driver $o alive" >&2; exit 1; fi; fi
echo $$ > $ROOT/driver.pid
rm -f $END
MINE="TUNE1206F PID $$ "
if [ $SMOKE = 1 ]; then PRIO_TEXT="TUNE-1206 final path smoke (${MLPA:--}, ${GNNA:--}: 100 steps each; ~6 min)"
else PRIO_TEXT="TUNE-1206 finals (mlp ${MLPA:--}, gnn ${GNNA:--}; ~1-1.5 GPU h)"; fi
trap 'own_prio && rm -f $PRIO' EXIT
trap 'exit 143' TERM; trap 'exit 130' INT; trap 'exit 129' HUP
fail() { say "FAIL $*"; release_gpu; echo "FAIL $* ($(date -u +%FT%TZ))" > $END; exit 1; }
p=$(all_problems); [ -z "$p" ] || fail "pins:$p"
if [ $SMOKE = 0 ]; then g=$(gate_problems); [ -z "$g" ] || fail "gate (the fresh-fold gate reading must pass for this arm; nothing trained):$g"; fi
say "driver PID $$ start ($MODE); pins ok; gate readings $([ $SMOKE = 1 ] && echo 'not checked (smoke)' || echo pass); lib $(echo $PIN_LIB | cut -c1-16), trainer $(sha $TRAINER | cut -c1-16), check $(sha $CHK | cut -c1-16), reader $(sha $RD | cut -c1-16)"
for j in $JOBS; do say "  $j: $(jcmd $j)$( [ -n "$(extra_train ${KIND[$(job_arm $j)]})" ] && echo " $(extra_train ${KIND[$(job_arm $j)]})")"; done
wait_lock_open
exec 9> $LOCK
adopt_states
run_loop
release_gpu
ok=""; bad=""
for a in $MLPA $GNNA; do
  if [ "$(jstate $a:final)" = DONE ]; then ok="$ok $a"; [ $SMOKE = 1 ] || echo "DONE $(date -u +%FT%TZ) final weights $ROOT/$a/w/final" > $ROOT/$a/END
  else bad="$bad $a($(jstate $a:final))"; [ $SMOKE = 1 ] || echo "FAIL $(date -u +%FT%TZ) $(cat $ROOT/$a/status/final 2> /dev/null)" > $ROOT/$a/END; fi
done
if [ $SMOKE = 1 ]; then
  smoke_cleanup
  echo "SMOKE_DONE $(date -u +%FT%TZ) jobs:$(for j in $JOBS; do printf ' %s=%s' $j "$(jstate $j)"; done)" > $END
  say "$(cat $END)"; exit 0
fi
if [ -z "$bad" ]; then echo "DONE $(date -u +%FT%TZ) mlp=${MLPA:--} gnn=${GNNA:--}" > $END; else echo "FAIL finals:$bad ($(date -u +%FT%TZ))" > $END; fi
say "$(cat $END)"
