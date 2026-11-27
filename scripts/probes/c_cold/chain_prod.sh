#!/bin/bash
# Production-scale cold reading of C (registered: docs/experiments.md 2026-11-06 15:21, 生产规模读数 + 最终 B 融合读数), unattended and resumable:
# per seed, the base refit (scripts/probes/c_cold/prod_rank.py, 27 threads as the stored runs) -> the reproduction test against the stored tuned
# cold run (prod_check.py; the chain stops when |main cell difference| > 0.002) -> C; then the base's constructions against the stored ones
# (prod_read.py --stage base; stops on failure) -> the readings (i), (ii), (iii) -> the final cold rankers with C, only if (i) passes (after the
# base's final.txt is compared with the stored one, a check of the --final convention). Every fit is skipped when its outputs exist.
cd /root/Enveda-CASMI-2026 || exit 1
source .venv/bin/activate
L=runs/logs/c_cold_prod_chain.log
O=runs/probes/c_cold_prod
log() { echo "[$(date -u +%H:%M:%S) UTC / $(TZ=America/Phoenix date +%H:%M) AZ] $*" >> $L; }
fitted() { local d=$O/$1_s$2; for k in 0 1 2 3 4; do [ -f $d/oof_f$k.npy ] && [ -f $d/fold_$k.txt ] || return 1; done; return 0; }
fit() {   # arm seed
  if fitted $1 $2; then log "$1 seed $2: all folds exist"; return 0; fi
  log "$1 seed $2: fitting the missing folds"
  python -u scripts/probes/c_cold/prod_rank.py --arm $1 --seed $2 --folds 0,1,2,3,4 --threads 27 >> runs/logs/c_cold_prod_$1_s$2.log 2>&1
  local code=$?
  log "$1 seed $2: exit $code ($(python -c "import json; d=json.load(open('$O/$1_s$2/fits.json')); print('; '.join(f\"{k} best {v['best_iteration']} dev {v['dev_map25']:.4f} {v['minutes']} min\" for k, v in d.items()))" 2>/dev/null))"
  fitted $1 $2 || { log "$1 seed $2: folds missing after the fit -> chain stops"; exit 1; }
}
log "chain start (pid $$)"
for s in 0 1 2; do
  fit base $s
  python -u scripts/probes/c_cold/prod_check.py --seed $s --folds 0,1,2,3,4 > runs/logs/c_cold_prod_check_s$s.log 2>&1
  code=$?
  log "reproduction test seed $s: $(tail -1 runs/logs/c_cold_prod_check_s$s.log) (exit $code; $O/repro_s$s.json)"
  if [ $code -ne 0 ]; then log "reproduction test seed $s failed -> chain stops before C"; exit 1; fi
  fit C $s
done
python -u scripts/probes/c_cold/prod_read.py --stage base > runs/logs/c_cold_prod_read_base.log 2>&1
code=$?
log "base constructions against the stored ones: exit $code; $(grep -E '^\| (cold|x17|final_B)' runs/logs/c_cold_prod_read_base.log | tr '\n' ' ')"
if [ $code -ne 0 ]; then log "the base's constructions do not reproduce the stored ones -> chain stops before reading C"; exit 1; fi
python -u scripts/probes/c_cold/prod_read.py --stage all > runs/logs/c_cold_prod_read.log 2>&1 || { log "readings failed (runs/logs/c_cold_prod_read.log)"; exit 1; }
GATE=$(python -c "import json; print('PASS' if json.load(open('$O/prod_read.json'))['gate_i_passed'] else 'FAIL')")
SWAP=$(python -c "import json; d=json.load(open('$O/prod_read.json'))['swap']; print('MET' if all(d.values()) else 'NOT MET', d)")
log "readings done: gate (i) $GATE; swap condition $SWAP ($O/prod_read.md)"
if [ "$GATE" = PASS ]; then
  if [ ! -f $O/base_s0/final.txt ]; then
    log "final convention check: base seed 0 final.txt"
    python -u scripts/probes/c_cold/prod_rank.py --arm base --seed 0 --folds "" --final --threads 27 >> runs/logs/c_cold_prod_base_s0.log 2>&1
  fi
  python -u scripts/probes/c_cold/prod_check.py --seed 0 --folds 0,1,2,3,4 --final > runs/logs/c_cold_prod_check_final.log 2>&1
  log "final convention check: $(grep 'final.txt' runs/logs/c_cold_prod_check_final.log)"
  for s in 0 1 2; do
    if [ ! -f $O/C_s$s/final.txt ]; then
      log "final C ranker seed $s"
      python -u scripts/probes/c_cold/prod_rank.py --arm C --seed $s --folds "" --final --threads 27 >> runs/logs/c_cold_prod_C_s$s.log 2>&1
      log "final C ranker seed $s: exit $? ($(python -c "import json; v=json.load(open('$O/C_s$s/fits.json'))['final']; print(f\"best {v['best_iteration']} dev {v['dev_map25']:.4f} {v['minutes']} min\")" 2>/dev/null))"
    fi
  done
else
  log "gate (i) failed: no final C rankers (registered: only if (i) passes)"
fi
log "chain end"
touch $O/chain_done
