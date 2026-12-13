#!/bin/bash
# S_g6 smoke chain (appendix D): the equivalence gate, the stand-in replacement smoke and the reader's dry runs, all with the final code,
# one process at a time (each <= ~12 GB RSS, <= 8 threads, no GPU; fits the S_g5 build window's 15 GB). Writes runs/probes/sg6/{equiv,
# smoke_rep,smoke_read}; progress in runs/probes/sg6/smoke_chain.out.
cd /root/Enveda-CASMI-2026 || exit 1
H=/root/wt-sg6/scripts/probes/sg6; PY=.venv/bin/python
TP="$PY $H/treepeak.py"
P=runs/probes/sg6; E=$P/equiv; B=$P/smoke_rep; RD=$P/smoke_read
mkdir -p $E/logs $B/logs $RD
step() { echo "[$(date -u +%FT%TZ)] $*" >> $P/smoke_chain.out; }
step "chain start PID $$ (s6_inputs $(sha256sum $H/s6_inputs.py | cut -c1-16), build_s6 $(sha256sum $H/build_s6.py | cut -c1-16), read_s6 $(sha256sum $H/read_s6.py | cut -c1-16), g6c $(sha256sum $H/g6c.py | cut -c1-16))"
A="--tag equiv --mlp PROD --gnn L24"
$TP --out $E/logs/peak_assemble.json -- $PY -I $H/s6_assemble.py $A > $E/logs/assemble.log 2>&1; step "equiv assemble rc=$?"
for f in mlp gnn; do $TP --out $E/logs/peak_eqres_$f.json -- $PY -I $H/s6_gate_res.py $A --equiv-residual $f > $E/logs/eqres_$f.log 2>&1; step "equiv residual $f rc=$?"; done
$PY -I $H/s6_gate_res.py $A --path mlp $E/runs/fwdcv_20261207T081857Z > $E/logs/path_gate_mlp.log 2>&1; step "equiv path gate mlp (CPU run) rc=$?"
$PY -I $H/s6_gate_res.py $A --path gnn $E/runs/fwdcv_20261207T082331Z > $E/logs/path_gate_gnn.log 2>&1; step "equiv path gate gnn (CPU run) rc=$?"
$TP --out $E/logs/peak_inputs_f0.json -- $PY -I $H/s6_inputs.py $A --fold 0 --keep-table > $E/logs/inputs_f0.log 2>&1; step "equiv inputs f0 rc=$?"
S6_BUILD_THREADS=8 $TP --out $E/logs/peak_build_smoke_standin.json -- $PY -I $H/build_s6.py $A --stage build --fold 0 --smoke --trees-only --standin-s5 \
  > $E/logs/build_smoke_standin.log 2>&1; step "equiv build smoke (S_g5 trees as stand-in, fold 0) rc=$?"
for k in 1 2 3 4; do $TP --out $E/logs/peak_inputs_f$k.json -- $PY -I $H/s6_inputs.py $A --fold $k > $E/logs/inputs_f$k.log 2>&1; step "equiv inputs f$k rc=$?"; done
R="--tag smoke_rep --mlp PRODGNN --gnn L768"
$PY -I $H/s6_assemble.py $R > $B/logs/assemble.log 2>&1; step "rep assemble rc=$?"
for f in mlp gnn; do $PY -I $H/s6_gate_res.py $R --equiv-residual $f > $B/logs/eqres_$f.log 2>&1; step "rep residual $f rc=$?"; done
$TP --out $B/logs/peak_inputs_f0.json -- $PY -I $H/s6_inputs.py $R --fold 0 --keep-table > $B/logs/inputs_f0.log 2>&1; step "rep inputs f0 rc=$?"
$PY -I $H/smoke_known_answer.py /dev/shm/casmi_sg6/smoke_rep/inputs/base_f0/inputs.parquet $B/known_answer_f0.json > $B/logs/known_answer.log 2>&1; step "rep known answers rc=$?"
S6_BUILD_THREADS=8 $TP --out $B/logs/peak_build_smoke.json -- $PY -I $H/build_s6.py $R --stage build --fold 0 --smoke --sg-only --trees-only \
  > $B/logs/build_smoke.log 2>&1; step "rep build smoke (S_g's trees, L6 block and gates with stand-in values) rc=$?"
t=/dev/shm/casmi_sg6/smoke_rep/inputs/base_f0/inputs.parquet
[ -f $t ] && rm -f $t && printf '%s S_g6 (smoke_chain.sh) deleted %s (smoke_rep fold-0 table, 1.9 GB RAM, recorded in %s/gates/inputs6_f0.json; regenerable)\n' "$(date -u +%FT%TZ)" $t $B >> deletions.log
echo '{"mlp": null, "gnn": "STANDIN"}' > $RD/arms.json
$PY -I $H/read_s6.py --tag smoke_read --make-s5-standin $RD/s5standin > $RD/make.log 2>&1 \
  && $PY -I $H/read_s6.py --tag smoke_read --make-dry $RD/dry_sg/ranks --from archive >> $RD/make.log 2>&1 \
  && $PY -I $H/read_s6.py --tag smoke_read --make-dry $RD/dry_s5/ranks --from s5 --s5-dir $RD/s5standin >> $RD/make.log 2>&1; step "reader dry tables rc=$?"
for kind in sg s5; do
  $TP --out $RD/peak_dry_$kind.json -- $PY -I $H/read_s6.py --tag smoke_read --dry --kind $kind --ranks $RD/dry_$kind/ranks --out $RD/dry_$kind/out \
    --s5-dir $RD/s5standin > $RD/dry_$kind.log 2>&1; step "reader dry run $kind (S_g5 stand-in := S_g4) rc=$?"
done
step "CHAIN_END"
