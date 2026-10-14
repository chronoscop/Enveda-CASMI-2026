#!/bin/bash
# Family consensus for every source (review section 26, step 2): the learned-parent generation of prank_gen.sh again with
# --count-known (pool structures the parents reach, with their number of distinct parents; generated candidates
# unchanged, checked against the earlier run), then the prank_gen configuration + --family (fam_parents / fam_rank /
# fam_gap for pool, PubChem and generated rows), three seeds, against the prank_gen seeds and the old-generator seeds.
# The generation starts at once (CPU only, independent of pending results); the M3 seeds wait for the k_p and gen_parents chains.
cd /root/Enveda-CASMI-2026 || exit 1
source .venv/bin/activate
log() { echo "[$(TZ=America/Phoenix date +%H:%M:%S)] $*"; }
PCX=runs/pcx_20261011T154602Z
PL=$(grep -m1 "Run directory" runs/logs/prank_lists.log | awk '{print $3}')
GEN=$(grep -m1 "Run directory" runs/logs/prank_gen_cv.log | awk '{print $3}')
log "generation with known-structure counts ($PL)"
nice -n 5 python -u scripts/generation_cv.py --pubchem-run $PCX --top-parents 100 --chunk-size 50 --workers 14 --b-share 0.2 --parents $PL --count-known \
    > runs/logs/family_gen_cv.log 2>&1 || { log "generation failed"; exit 1; }
FAM=$(grep -m1 "Run directory" runs/logs/family_gen_cv.log | awk '{print $3}')
python - "$GEN" "$FAM" > runs/logs/family_check.log 2>&1 <<'PY' || { log "the generated candidates differ from $GEN"; exit 1; }
import sys, pandas as pd
def table(run):
    c = pd.read_parquet(f"{run}/candidates.parquet", columns=["qidx", "gen_id", "gen_parents", "gen_rank", "gen_edit"])
    k = pd.read_parquet(f"{run}/structures.parquet", columns=["gen_id", "official_key"]).set_index("gen_id").official_key
    return c.assign(key=k.reindex(c.gen_id).to_numpy()).drop(columns="gen_id").sort_values(["qidx", "key"]).reset_index(drop=True)
a, b = table(sys.argv[1]), table(sys.argv[2])
same = len(a) == len(b) and (a.values == b.values).all()
print(f"rows {len(a):,} / {len(b):,}; identical (qidx, key, gen_parents, gen_rank, gen_edit): {same}")
sys.exit(0 if same else 1)
PY
log "waiting for the k_p and gen_parents chains (one ranker job at a time)"
while screen -ls | grep -qE "[.](kpfull|gpar)[[:space:]]"; do sleep 60; done
FR=$(grep -m1 "Run directory" runs/logs/prank_frag.log | awk '{print $3}')
F1=$(grep -m1 "Run directory" runs/logs/prank_fwd.log | awk '{print $3}'); F2=$(grep -m1 "Run directory" runs/logs/prank_gfwd.log | awk '{print $3}'); F3=$(grep -m1 "Run directory" runs/logs/prank_ffwd.log | awk '{print $3}')
AX=$(grep -m1 "Run directory" runs/logs/c1twin_match.log | awk '{print $3}')
COMMON="--m1-run runs/m1_20261011T042236Z --m2-run runs/m2_20261011T051116Z --pubchem $PCX --a-np-share 0.5 --popularity artifacts/pubchem_popularity/c1d1429c293bbf9a --popularity-weights --e-share 0.3 --reference runs/refcv_20261012T064806Z --drop-features q_tims --class1-twins $AX --ax-share 0.5 --f3 0.25 --generated $GEN --fragments $FR --forward $F1,$F2,$F3"
NEWS=""; PRANK=""; OLD=""
for seed in 0 1 2; do
    log "subset M3 with family consensus, seed $seed"
    python -u scripts/train_m3.py $COMMON --family $FAM --seed $seed > runs/logs/family_m3_s$seed.log 2>&1 || { log "M3 failed"; exit 1; }
    NEWS="$NEWS${NEWS:+,}$(grep -m1 "Run directory" runs/logs/family_m3_s$seed.log | awk '{print $3}')"
    PRANK="$PRANK${PRANK:+,}$(grep -m1 "Run directory" runs/logs/prank_m3_s$seed.log | awk '{print $3}')"
    OLD="$OLD${OLD:+,}$(grep -m1 "Run directory" runs/logs/ffwd_subset_new_s$seed.log | awk '{print $3}')"
done
python scripts/scenario_table.py $NEWS $PRANK > runs/logs/family_scenario.log 2>&1
python scripts/scenario_table.py $NEWS $OLD > runs/logs/family_vs_old_scenario.log 2>&1
log "family consensus on the subset done: $NEWS against $PRANK (and the old generator $OLD)"
