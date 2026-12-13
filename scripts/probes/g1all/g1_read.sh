#!/bin/bash
# R52 supplement 3 (G1-ALL) readings of the local gates after g1_chain.sh (CPU, cores 32-47, CUDA hidden), modelled on
# scripts/probes/gateoff/go_read.sh:
#   G3/G2  g3_compare.py (the twin run: v61 vs v62 in one process; the G2 run's shadow; G2 vs the twin's v61 report only)
#   G4     the v62 notebook smoke: check_xenc_smoke (run-side lines + T4 time + memory) and supp15_x against v61's local notebook smoke
#          (runs/probes/gateoff/deploy/g3_nb_smoke, xenc_rows 040d0260...) and against G4c (v61's smoke rerun, same session);
#          kappa_smoke_check; check_gate_gl (expect s, inf); g5_g1_check (the v62 lines; G4c's cells report only); smoke_compare
#          (stop items); log lines; landed package = the v62 code dataset's MANIFEST
#     bash scripts/probes/g1all/g1_read.sh [g3|g4|all]
cd /root/Enveda-CASMI-2026 || exit 1
D=runs/probes/g1all/deploy; S=/root/wt-xenc-deploy/scripts/probes/xenc_deploy; PY=".venv/bin/python -I -B"
CG=/root/wt-xenc-deploy/scripts/probes/gnnlong_step2/check_gate_gl.py
SPEC=2286baa0ec21f857f6a5bcd4e7a9382576f928a9e906b0b25e70614216d8f778
V61L=runs/probes/gateoff/deploy/g3_nb_smoke; V61L_ROWS=040d026065f48ed65f4616d55680bf45ef6ee267973337d75f415d8bfa86d69b
V56S=runs/probes/deploy5/kaggle6p/local_nb_smoke
export NUMPY_MADVISE_HUGEPAGE=0 CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=4
T="taskset -c 32-47"
log() { echo "[$(TZ=America/Phoenix date '+%F %T') AZ] $*" | tee -a $D/logs/read.log; }
what=${1:-all}

if [ "$what" = g3 ] || [ "$what" = all ]; then
$T $PY scripts/probes/g1all/g3_compare.py --g3 $D/g3_e180 --g2 $D/g2_e180 --out $D/g3_compare.json > $D/logs/g3_compare.log 2>&1
log "G3/G2 g3_compare exit $?"
fi

if [ "$what" = g4 ] || [ "$what" = all ]; then
G=$D/g4_nb_smoke; C=$D/g4c_v61_nb_smoke_rerun
$T $PY $S/check_xenc_smoke.py --run $G --spec-sha $SPEC --ref $V61L --v56 $V56S --out $G/check.json > $G/check.log 2>&1; log "G4 check_xenc_smoke exit $?"
$T $PY $S/check_xenc_smoke.py --run $C --spec-sha $SPEC --ref $V61L --v56 $V56S --out $C/check.json > $C/check.log 2>&1; log "G4c check_xenc_smoke exit $?"
$T $PY $S/supp15_x.py --run $G --ref $V61L --expect-ref-sha $V61L_ROWS --xenc-m-manifest --a-drift-max 0.10 --out $G/supp15_vs_v61_local.json \
  > $G/supp15_vs_v61_local.log 2>&1; log "G4 supp15_x vs v61 local smoke exit $?"
C_ROWS=$(sha256sum $C/xenc_rows.parquet | cut -d' ' -f1)
$T $PY $S/supp15_x.py --run $G --ref $C --expect-ref-sha $C_ROWS --xenc-m-manifest --a-drift-max 0.10 --out $G/supp15_vs_g4c.json \
  > $G/supp15_vs_g4c.log 2>&1; log "G4 supp15_x vs G4c (same session) exit $?"
$T $PY $S/supp15_x.py --run $C --ref $V61L --expect-ref-sha $V61L_ROWS --xenc-m-manifest --a-drift-max 0.10 --out $C/supp15_vs_v61_local.json \
  > $C/supp15_vs_v61_local.log 2>&1; log "G4c supp15_x vs v61 local smoke exit $? (noise floor)"
$T $PY scripts/probes/v60/kappa_smoke_check.py --run $G --kappa 0.75 --out $G/kappa_check.json > $G/kappa_check.log 2>&1
log "G4 kappa_smoke_check exit $?"
PYTHONPATH=/root/wt-xenc-deploy/src $T .venv/bin/python -B $CG run $G --expect s --threshold inf --out $G/check_gate.json > $G/check_gate.log 2>&1
log "G4 check_gate_gl (expect s, inf) exit $?"
$T $PY scripts/probes/g1all/g5_g1_check.py --run $G --log $G/notebook.log --ref $C --out $G/g1_check.json > $G/g1_check.log 2>&1
log "G4 g5_g1_check exit $?"
$T $PY scripts/probes/g1all/g5_g1_check.py --run $C --log $C/notebook.log --out $C/g1_check_expected_fail.json > $C/g1_check.log 2>&1
log "G4c g5_g1_check on v61's smoke exit $? (expected 1: the check tells v61 from v62)"
CUDA_VISIBLE_DEVICES= $T .venv/bin/python runs/probes/gnnlong/step2/kaggle/smoke_compare.py --run $G --log $G/notebook.log \
  --ref-gl $V61L --ref-aprime runs/probes/gnnlong/step2/dgates/SK_aprime --ref-kaggle outputs/kaggle_v52 \
  --embedded-sha $G/embedded_pkg_sha256.txt --commit b287ae7 --out $G/smoke_compare.json > $G/smoke_compare.log 2>&1
log "G4 smoke_compare exit $? (stop: $(.venv/bin/python -c "import json; print(json.load(open('$G/smoke_compare.json')).get('stop'))" 2>&1))"
grep -E "casmi modules from|Extra reference spectra|loading failed|submission.csv validated|XENC: |XENC-M kappa|gnnlong gate|Source shift" $G/notebook.log > $G/log_lines.txt
log "G4 log lines: $(wc -l < $G/log_lines.txt); loading failed: $(grep -c 'loading failed' $G/notebook.log)"
$PY - $G $D/code_ds/MANIFEST.json > $G/pkg_vs_manifest.txt << 'EOF'
import json, sys
from pathlib import Path
run, man = Path(sys.argv[1]), json.load(open(sys.argv[2]))["files_sha256"]
got = {}
for line in (run / "embedded_pkg_sha256.txt").read_text().splitlines():
    h, p = line.split(maxsplit=1)
    got[p[2:] if p.startswith("./") else p] = h
got = {k[len("casmi/"):] if k.startswith("casmi/") else k: v for k, v in got.items()}
print(len(got), got == man)
EOF
log "G4 landed package vs v62 code dataset MANIFEST: $(cat $G/pkg_vs_manifest.txt)"
fi
log "G1_READ_DONE ($what)"
