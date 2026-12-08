#!/bin/bash
# S_g7 smoke (tag smoke7; nothing of the real run directory runs/probes/sg7/cv/s2 is touched): the driver's --check, the fold-0 input table
# (s7_inputs.py), synthetic 91-feature stand-in models (smoke_standin7.py; oof predicted from S_g7's table by the models' own API), the
# fold-0 smoke build with every group (S_g's real HS / HCS / NMS / NCS + the stand-ins as H7 / HC7 / NM7 / NC7: G-L, G-L768, G-FFL,
# G-F48, G-d 24 / 24, G-a' main / cs / seen, r3-48, G-s48, S_g7 constructions), G-c7 on the stand-ins (code path; expected to fail: they
# are not S_g5-recipe models), and the reader's two dry runs with the real tables (S_g7 := S_g's archive -> every D7-type number 0, J =
# S_g's read.json, D75 = -D5 incl. se_boot / sigma, world vs S_g5 = -D5's; S_g7 := S_g5's build -> every S_g7 - S_g5 number 0, D7 = D5's
# reference numbers). Progress in runs/probes/sg7/cv/smoke7/smoke7.out.
#   cd /root/Enveda-CASMI-2026 && setsid nohup bash /root/wt-sg7/scripts/probes/sg7/smoke7.sh > /dev/null 2>&1 < /dev/null &
cd /root/Enveda-CASMI-2026 || exit 1
H=/root/wt-sg7/scripts/probes/sg7; PY=.venv/bin/python; TP="$PY /root/wt-sg7/scripts/probes/sg6/treepeak.py"
S=runs/probes/sg7/cv/smoke7; L=$S/logs; SI=/dev/shm/casmi_sg7/smoke7/standin
mkdir -p $L
step() { echo "[$(date -u +%FT%TZ) | $(TZ=America/Phoenix date '+%m-%d %H:%M:%S') AZ] $*" >> $S/smoke7.out; }
step "smoke start PID $$ (g7c $(sha256sum $H/g7c.py | cut -c1-16), s7_inputs $(sha256sum $H/s7_inputs.py | cut -c1-16), build_s7 $(sha256sum $H/build_s7.py | cut -c1-16), read_s7 $(sha256sum $H/read_s7.py | cut -c1-16), s7_train $(sha256sum $H/s7_train.sh | cut -c1-16))"
bash $H/s7_train.sh --check > $L/check.log 2>&1; step "s7_train.sh --check rc=$?"
$TP --out $L/peak_inputs_f0.json -- $PY -I $H/s7_inputs.py --tag smoke7 --fold 0 >> $L/inputs_f0.log 2>&1; step "inputs fold 0 rc=$?"
if [ ! -f $SI/standin.json ]; then
  $TP --out $L/peak_standin.json -- $PY -I $H/smoke_standin7.py --tag smoke7 --fold 0 --out $SI > $L/standin.log 2>&1; step "stand-in models rc=$?"
fi
S7_BUILD_THREADS=12 $TP --out $L/peak_build_smoke.json -- $PY -I $H/build_s7.py --tag smoke7 --stage build --fold 0 --smoke --standin $SI \
  > $L/build_smoke.log 2>&1; step "fold-0 smoke build (all groups; stand-ins as S_g7's) rc=$?"
$PY -I $H/build_s7.py --tag smoke7 --stage c7 --fold 0 --standin $SI > $L/c7_standin.json 2> $L/c7_standin.err; step "G-c7 on the stand-ins rc=$? (expected: pass false)"
D=$S/dry_chain
rm -rf $D
$PY -I $H/read_s7.py --tag smoke7 --make-dry $D/sg/ranks --from archive > $L/make_dry.log 2>&1 \
  && $PY -I $H/read_s7.py --tag smoke7 --make-dry $D/s5/ranks --from s5 >> $L/make_dry.log 2>&1; step "dry tables rc=$?"
for kind in sg s5; do
  $TP --out $L/peak_dry_$kind.json -- $PY -I $H/read_s7.py --tag smoke7 --dry --kind $kind --ranks $D/$kind/ranks --out $D/$kind/out > $L/dry_$kind.log 2>&1 &
done
wait
for kind in sg s5; do step "reader dry run $kind rc=$(python3 -c "import json; print(json.load(open('$L/peak_dry_$kind.json'))['rc'])" 2>/dev/null)"; done
step "SMOKE7_END"
