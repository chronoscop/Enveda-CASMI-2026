#!/bin/bash
# R50 GATE-OFF readings of the local gates after go_chain.sh (CPU, cores 24-39, CUDA hidden), modelled on v60_read.sh:
#   G3  check_xenc_smoke (run-side lines + T4 time + memory; ref_* report only) and supp15_x (D-M1) against v60's local notebook smoke
#       G4k (runs/probes/v60/g4k_nb_smoke, xenc_rows be25f3ad...); kappa_smoke_check (R44 rule, manifest record, link); check_gate_gl
#       (expect s, threshold inf: the smoke closes the gate); g3_compare (bytes / cells / manifest leaves against G4k); log lines;
#       landed package = the code dataset's MANIFEST
#   G2  g2_compare (the two full runs); check_gate_gl run on each (v60: rule at .8, min-each 0; v61: expect s at inf)
#     bash scripts/probes/gateoff/go_read.sh [g3|g2|all]
cd /root/Enveda-CASMI-2026 || exit 1
D=runs/probes/gateoff/deploy; S=/root/wt-xenc-deploy/scripts/probes/xenc_deploy; PY=".venv/bin/python -I -B"
CG=/root/wt-xenc-deploy/scripts/probes/gnnlong_step2/check_gate_gl.py
SPEC=2286baa0ec21f857f6a5bcd4e7a9382576f928a9e906b0b25e70614216d8f778
G4K=runs/probes/v60/g4k_nb_smoke; G4K_ROWS=be25f3ad343970f92d2e3a02d17a4d6fbb513554d8f0e92d6dc7fa620b1993b6
V56S=runs/probes/deploy5/kaggle6p/local_nb_smoke
export NUMPY_MADVISE_HUGEPAGE=0 CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=4
T="taskset -c 24-39"
log() { echo "[$(TZ=America/Phoenix date '+%F %T') AZ] $*" | tee -a $D/logs/read.log; }
what=${1:-all}

if [ "$what" = g3 ] || [ "$what" = all ]; then
G=$D/g3_nb_smoke
$T $PY $S/check_xenc_smoke.py --run $G --spec-sha $SPEC --ref $G4K --v56 $V56S --out $G/check.json > $G/check.log 2>&1; log "G3 check_xenc_smoke exit $?"
$T $PY $S/supp15_x.py --run $G --ref $G4K --expect-ref-sha $G4K_ROWS --xenc-m-manifest --out $G/supp15_vs_g4k.json > $G/supp15_vs_g4k.log 2>&1
log "G3 supp15_x vs v60 G4k exit $?"
$T $PY scripts/probes/v60/kappa_smoke_check.py --run $G --kappa 0.75 --out $G/kappa_check.json > $G/kappa_check.log 2>&1
log "G3 kappa_smoke_check exit $?"
PYTHONPATH=/root/wt-xenc-deploy/src $T .venv/bin/python -B $CG run $G --expect s --threshold inf --out $G/check_gate.json > $G/check_gate.log 2>&1
log "G3 check_gate_gl (expect s, inf) exit $?"
$T $PY scripts/probes/gateoff/g3_compare.py --run $G --ref $G4K --out $G/compare_vs_g4k.json > $G/compare_vs_g4k.log 2>&1
log "G3 g3_compare vs G4k exit $?"
grep -E "casmi modules from|Extra reference spectra|loading failed|submission.csv validated|XENC: |XENC-M kappa|gnnlong gate" $G/notebook.log > $G/log_lines.txt
log "G3 log lines: $(wc -l < $G/log_lines.txt); loading failed: $(grep -c 'loading failed' $G/notebook.log)"
$PY - $G runs/probes/v60/code_ds/MANIFEST.json > $G/pkg_vs_manifest.txt << 'EOF'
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
log "G3 landed package vs code dataset MANIFEST: $(cat $G/pkg_vs_manifest.txt)"
fi

if [ "$what" = g2 ] || [ "$what" = all ]; then
A=$D/g2_v60_full; B=$D/g2_v61_full
$T $PY scripts/probes/gateoff/g2_compare.py --v60 $A --v61 $B --out $D/g2_compare.json > $D/logs/g2_compare.log 2>&1; log "G2 g2_compare exit $?"
PYTHONPATH=/root/wt-xenc-deploy/src $T .venv/bin/python -B $CG run $A --expect rule --threshold 0.8 --min-each 0 --out $A/check_gate.json > $A/check_gate.log 2>&1
log "G2 v60 check_gate_gl (rule, .8, min-each 0) exit $?"
PYTHONPATH=/root/wt-xenc-deploy/src $T .venv/bin/python -B $CG run $B --expect s --threshold inf --out $B/check_gate.json > $B/check_gate.log 2>&1
log "G2 v61 check_gate_gl (expect s, inf) exit $?"
# the existing D5 comparator on the S + XENC lists (v61's submission = its S arm file, checked above): v61 vs the v60 run's S arm, 400
# molecules, first places must all be equal; W (s_w) side by side as the rerun noise floor
PYTHONPATH=/root/wt-xenc-deploy/src $T .venv/bin/python -B $CG compare --run $B --ref $A --file gl_gate_arm_s.csv --expect-molecules 400 \
  --noise-file gl_gate_arm_s_w.csv --out $D/g2_compare_d5_s.json > $D/logs/g2_compare_d5_s.log 2>&1
log "G2 check_gate_gl compare (v61 S arm vs v60 S arm, noise W) exit $?"
fi
log "GO_READ_DONE ($what)"
