#!/bin/bash
# Replication of the 'feature-diverse x17' (registered: docs/experiments.md 2026-11-07 06:15, 特征多样的 x17'复现), unattended and resumable:
# the cold base and the cold C refit with fresh LightGBM seeds 3, 4, 5 the production way (scripts/probes/c_cold/prod_rank.py: five folds, 27 threads,
# production's weights, row order and params; only the seed differs) -> the readings (scripts/probes/c_cold/rep_read.py: (i) cold alone, (ii) x17 with
# the stored tuned hot runs and veto 0.6, (iii) final B gated with v_hi16s at s* >= 0.8; seeds 3-5 and, for information, 0-5) -> only if the
# registered gate on (iii) passes: the base's seed-0 final.txt against the stored one (the --final convention), then the final cold rankers with C
# for seeds 0, 1, 2. Every fit is skipped when its outputs exist.
cd /root/Enveda-CASMI-2026 || exit 1
source .venv/bin/activate
L=runs/logs/c_cold_rep_chain.log
R=runs/probes/c_cold_rep
P=runs/probes/c_cold_prod
mkdir -p $R
log() { echo "[$(date -u +%H:%M:%S) UTC / $(TZ=America/Phoenix date +%H:%M) AZ] $*" >> $L; }
fitted() { local d=$R/$1_s$2; for k in 0 1 2 3 4; do [ -f $d/oof_f$k.npy ] && [ -f $d/fold_$k.txt ] || return 1; done; return 0; }
fit() {   # arm seed
  if fitted $1 $2; then log "$1 seed $2: all folds exist"; return 0; fi
  log "$1 seed $2: fitting the missing folds"
  python -u scripts/probes/c_cold/prod_rank.py --arm $1 --seed $2 --folds 0,1,2,3,4 --threads 27 --out-root $R >> runs/logs/c_cold_rep_$1_s$2.log 2>&1
  local code=$?
  log "$1 seed $2: exit $code ($(python -c "import json; d=json.load(open('$R/$1_s$2/fits.json')); print('; '.join(f\"{k} best {v['best_iteration']} dev {v['dev_map25']:.4f} {v['minutes']} min\" for k, v in d.items()))" 2>/dev/null))"
  fitted $1 $2 || { log "$1 seed $2: folds missing after the fit -> chain stops"; exit 1; }
}
log "chain start (pid $$)"
for s in 3 4 5; do
  fit base $s
  fit C $s
done
python -u scripts/probes/c_cold/rep_read.py > runs/logs/c_cold_rep_read.log 2>&1 || { log "readings failed (runs/logs/c_cold_rep_read.log) -> chain stops"; exit 1; }
GATE=$(python -c "import json; print('PASS' if json.load(open('$R/rep_read.json'))['gate_passed'] else 'FAIL')")
log "readings done: registered gate on (iii) $GATE; $(python -c "import json; d=json.load(open('$R/rep_read.json'))['gate']; print('; '.join(f\"{k}: {v['value'][0]:+.4f} ({v['value'][1]:+.4f}..{v['value'][2]:+.4f}) {'yes' if v['holds'] else 'NO'}\" for k, v in d.items()))") ($R/rep_read.md)"
if [ "$GATE" = PASS ]; then
  if [ ! -f $P/base_s0/final.txt ]; then
    log "final convention check: base seed 0 final.txt"
    python -u scripts/probes/c_cold/prod_rank.py --arm base --seed 0 --folds "" --final --threads 27 >> runs/logs/c_cold_rep_final_base_s0.log 2>&1
  fi
  python -u scripts/probes/c_cold/prod_check.py --seed 0 --folds 0,1,2,3,4 --final > runs/logs/c_cold_rep_check_final.log 2>&1
  log "final convention check: $(grep 'final.txt' runs/logs/c_cold_rep_check_final.log)"
  for s in 0 1 2; do
    if [ ! -f $P/C_s$s/final.txt ]; then
      log "final C ranker seed $s"
      python -u scripts/probes/c_cold/prod_rank.py --arm C --seed $s --folds "" --final --threads 27 >> runs/logs/c_cold_rep_final_C_s$s.log 2>&1
      log "final C ranker seed $s: exit $? ($(python -c "import json; v=json.load(open('$P/C_s$s/fits.json'))['final']; print(f\"best {v['best_iteration']} dev {v['dev_map25']:.4f} {v['minutes']} min\")" 2>/dev/null))"
    fi
  done
else
  log "gate failed: no final C rankers (registered: the C line is closed)"
fi
log "chain end"
touch $R/chain_done
