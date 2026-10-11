#!/bin/bash
# rebuild_v2: resume of the E-twin rebuild with late settings (runs/rebuild_settings.env: K_P, POP, read right before the
# PubChem CV and M3 steps). Earlier: rebuild_etwin.sh / rebuild_from_m2.sh. Resume of rebuild_etwin.sh from the M2 step (M1 stage 1, score_m1 and the answer density are done:
# runs/m1_20261011T042236Z). Foundation rebuild with E twins (cv/design.py role class E: ~3,000 enveda-180 timsTOF class-2 components, so the CV
# has timsTOF class-2 queries and models stop learning the instrument as the class). Everything that depends on the
# folds is recomputed; finals (M2, MLP forward) are fold-independent and reused. GPU jobs run one at a time with a
# 3-minute pause between them (user: no long uninterrupted GPU load; 3 min is enough). Run from the main tree after merging.
#   cv asset -> M1 stage 1 -> score_m1 top300 -> answer density -> M2 M5-base folds -> MLP forward folds ->
#   bigger-GNN forward folds + final -> PubChem CV (k_f 50) -> generation -> forward CV (MLP, bigger GNN) ->
#   M3 combined config with E twins (e-share 0.3) and the paired control without them (e-share 0).
cd /root/Enveda-CASMI-2026 || exit 1
source .venv/bin/activate
log() { echo "[$(date -u +%H:%M:%S)] $*"; }
run_dir() { grep -m1 "Run directory" "$1" | awk '{print $3}'; }
pause() { log "GPU pause 3 min"; sleep 180; }
ANNOT=runs/annot_full_20261010T012540Z
POP=artifacts/pubchem_popularity/c1d1429c293bbf9a   # popularity prior, adopted in CV 2026-10-11

M1=runs/m1_20261011T042236Z
M2=runs/m2_20261011T051116Z
log "M2 (M5-base) folds, resumed"
python scripts/train_m2.py --resume "$M2" 2>&1 | tee -a runs/logs/rb_m2.log
[ -f "$M2/m2_scores.parquet" ] || { log "M2 failed"; exit 1; }
pause

MLP=""
for f in 0 1 2 3 4; do
  log "MLP forward fold $f"
  python scripts/train_forward.py --annot "$ANNOT" --m1-run "$M1" --fold $f 2>&1 | tee runs/logs/rb_fwd_mlp$f.log
  d=$(run_dir runs/logs/rb_fwd_mlp$f.log); [ -f "$d/best.pt" ] || { log "MLP fold $f failed"; exit 1; }
  MLP="$MLP,$f=$d"
done
MLP=${MLP#,}
pause

GNN=""
for f in 0 1 2 3 4; do
  log "bigger-GNN forward fold $f"
  python scripts/train_forward.py --annot "$ANNOT" --m1-run "$M1" --fold $f --encoder gnn --dim 512 --gnn-layers 8 2>&1 | tee runs/logs/rb_fwd_gnn$f.log
  d=$(run_dir runs/logs/rb_fwd_gnn$f.log); [ -f "$d/best.pt" ] || { log "GNN fold $f failed"; exit 1; }
  GNN="$GNN,$f=$d"
  pause
done
GNN=${GNN#,}
# The bigger-GNN final model is fold-independent: trained separately (screen gnnbigfinal, runs/logs/fwd_gnnbig_final.log).

source runs/rebuild_settings.env
PCX_EXTRA=""; [ "${K_P:-0}" -gt 0 ] && PCX_EXTRA="--k-p $K_P --index-popularity artifacts/pubchem_index_popularity/8b181373709bfcbe"
log "PubChem CV (k_f 50, k_p ${K_P:-0}) with $MLP"
python scripts/pubchem_cv.py --m1-run "$M1" --m2-run "$M2" --k-f 50 --forward-max 5000 --forward-models "$MLP" $PCX_EXTRA 2>&1 \
  | grep -v "UserWarning\|torch.as_tensor" | tee runs/logs/rb_pcx.log
PCX=$(run_dir runs/logs/rb_pcx.log); [ -f "$PCX/candidates.parquet" ] || { log "PubChem CV failed"; exit 1; }
log "generation CV"
python scripts/generation_cv.py --pubchem-run "$PCX" 2>&1 | tee runs/logs/rb_gen.log
GEN=$(run_dir runs/logs/rb_gen.log); [ -f "$GEN/candidates.parquet" ] || { log "generation CV failed"; exit 1; }
log "forward CV (MLP, bigger GNN)"
python scripts/forward_cv.py --models "$MLP" --pubchem-run "$PCX" --generated-run "$GEN" 2>&1 | tee runs/logs/rb_fwdcv_mlp.log
FM=$(run_dir runs/logs/rb_fwdcv_mlp.log)
python scripts/forward_cv.py --models "$GNN" --pubchem-run "$PCX" --generated-run "$GEN" 2>&1 | tee runs/logs/rb_fwdcv_gnn.log
FG=$(run_dir runs/logs/rb_fwdcv_gnn.log)
[ -f "$FM/scores.parquet" ] && [ -f "$FG/scores.parquet" ] || { log "forward CV failed"; exit 1; }

source runs/rebuild_settings.env
POP_ARG=""; [ -n "$POP" ] && POP_ARG="--popularity $POP"
log "M3 with E twins (e-share 0.3), popularity: ${POP:-none}"
python scripts/train_m3.py --m1-run "$M1" --m2-run "$M2" --pubchem "$PCX" --generated "$GEN" --forward "$FM,$FG" --a-np-share 0.5 \
  $POP_ARG --e-share 0.3 --final 2>&1 | tee runs/logs/rb_m3_e03.log
M3E=$(run_dir runs/logs/rb_m3_e03.log)
log "M3 control without E twins in training (e-share 0), paired"
python scripts/train_m3.py --m1-run "$M1" --m2-run "$M2" --pubchem "$PCX" --generated "$GEN" --forward "$FM,$FG" --a-np-share 0.5 \
  $POP_ARG --e-share 0 --baseline-m3 "$M3E" 2>&1 | tee runs/logs/rb_m3_e0.log
log "rebuild done: M1 $M1, M2 $M2, PCX $PCX, GEN $GEN, M3 $M3E (control $(run_dir runs/logs/rb_m3_e0.log))"
