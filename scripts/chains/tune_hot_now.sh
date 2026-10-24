#!/bin/bash
# A2 hot side started early (2026-10-24, user: use the idle cores). Niced (19): the running ffwd2cold / gnn2cold arms keep their CPU and this
# takes the idle cycles (their single-threaded phases and LightGBM's serial parts, ~4-14 of 27.2 cores); once they end it gets all 24
# threads. Hot features are settled (FragForward and GNN two-seed both out on the hot side): F1, F2, F3 production. Memory: train_m3 peaks
# below 75 GB with these caches, the arms hold ~40 GB. Same dump and arms as scripts/chains/tune_rankers.sh (registered 20:26 UTC).
cd /root/Enveda-CASMI-2026 || exit 1
source .venv/bin/activate
log() { echo "[$(TZ=America/Phoenix date +%H:%M:%S)] $*"; }
eval "$(tr ' ' '\n' < runs/logs/set3ts_inputs.txt)"   # GEN FR F1 F2 F3
COMMON="--m1-run runs/m1_20261011T042236Z --m2-run runs/m2_20261011T051116Z --a-np-share 0.5 \
--popularity artifacts/pubchem_popularity/c1d1429c293bbf9a --e-share 0.3 --reference runs/refcv_20261012T064806Z \
--drop-features q_tims --generated $GEN --family $GEN --class1-twins runs/c1twin_20261012T224858Z --ax-share 0.5 --x3 \
--structure-prior smiles --popularity-split artifacts/pubchem_popularity_split/9e71507dfb34b1e4 \
--pubchem runs/pcx_20261014T172314Z --pc-k-p 50 --fragments $FR --f3 0.25 --seed 0"
ARMS=$(cat runs/probes/tune/arms.txt)
log "hot: dump the ranker inputs (forward $(basename $F1), $(basename $F2), $(basename $F3))"
nice -n 19 python -u scripts/train_m3.py $COMMON --forward $F1,$F2,$F3 --objective rank_xendcg \
  --dump-ranker-inputs runs/probes/tune/hot_inputs.parquet > runs/logs/tune_hot_dump.log 2>&1 || { log "hot dump failed"; log "tune hot failed"; exit 1; }
log "hot: 25 arms on fold 0"
nice -n 19 python -u scripts/probes/ranker_params.py --inputs runs/probes/tune/hot_inputs.parquet --m3-run $(cut -d, -f1 runs/logs/xendcg_runs.txt) \
  --objective rank_xendcg --arms "$ARMS" --seeds 0 --threads 24 --save-scores --out runs/probes/tune/hot_arms > runs/logs/tune_hot_arms.log 2>&1 \
  || { log "hot arms failed"; log "tune hot failed"; exit 1; }
log "tune hot done"
