#!/bin/bash
# XENC deployment (TUNE registration R20 supplements 5 / 7): deploy5's local_nb_smoke_g5.sh with the XENC overlay dataset staged next to
# the bundle (/kaggle/input/<xenc slug>, hard links) and XENC's smoke outputs copied (xenc_rows.parquet, gl_gate_arm_s_w.csv):
#     flock /tmp/casmi_gpu.lock bash local_nb_smoke_x.sh <notebook.ipynb> <bundle folder> <slug> <out folder> <overlay folder> <xenc slug>
# The notebook must be built with --xenc-dataset / --xenc-dir (the overlay's spec SHA256) and --smoke-gate-closed (the smoke's 20
# molecules then take the S arm + XENC); the placeholder's SHA256 makes the run a smoke (20 molecules, strict).
# Local smoke of the built Kaggle notebook, with its inputs laid out as the kernel sees them
# (/kaggle/input/competitions/<competition>, datasets at /kaggle/input/<slug> as in the v52 Kaggle log; every file a hard link) and the
# notebook's own run() defaults (/kaggle/working, /tmp/casmi_work, smoke detection by the placeholder's SHA256 -> 20 molecules).
# Meant to run under the GPU lock:   flock /tmp/casmi_gpu.lock bash local_nb_smoke.sh
# /kaggle exists only while this script runs (no other job on the machine may see it: the external chain waits on the same lock);
# it is removed (hard links only) together with /tmp/casmi_work before the lock is released. Outputs: $OUT.
set -uo pipefail
REPO=/root/Enveda-CASMI-2026
K=$REPO/runs/probes/gnnlong/step2/kaggle          # S_g's nb_runner.py (unchanged)
NB=$(realpath ${1:?notebook}); BUNDLE=$(realpath ${2:?bundle folder}); SLUG=${3:?slug}; OUT=$(realpath -m ${4:?out folder})
XOV=$(realpath ${5:?xenc overlay folder}); XSLUG=${6:?xenc slug}
CODE=${7:-}; CSLUG=${8:-}   # optional: the code dataset folder (casmi/ + README / MANIFEST) and its slug (build_submission --code-dataset)
PY=$REPO/.venv/bin/python
I=/kaggle/input
D=$I
C=$I/competitions/enveda-CASMI26-molecule-id-mass-spectra
log() { echo "[$(TZ=America/Phoenix date '+%Y-%m-%d %H:%M:%S') AZ] $*" | tee -a $OUT/smoke.log; }
free_gb() { df -BG --output=avail / | tail -1 | tr -dc '0-9'; }
mkdir -p $OUT
log "start: PID $$, lock held, notebook sha256 $(sha256sum $NB | cut -c1-16), disk $(free_gb) GB free"
if [ -e /kaggle ] || [ -e /tmp/casmi_work ]; then log "ABORT: /kaggle or /tmp/casmi_work exists (not ours)"; exit 2; fi
n=0
while [ "$(free_gb)" -lt ${MIN_FREE_GB:-15} ]; do   # R50 gate-off copy: threshold MIN_FREE_GB (default 15, as the original); the external run's work folder is dropped right after its lock is released
  n=$((n + 1)); [ $n -gt 12 ] && { log "ABORT: disk $(free_gb) GB free < ${MIN_FREE_GB:-15} GB"; exit 3; }; sleep 10
done
cleanup() {
  local sz; sz=$(du -sh /tmp/casmi_work 2>/dev/null | cut -f1)
  rm -rf /kaggle /tmp/casmi_work
  echo "$(TZ=America/Phoenix date '+%Y-%m-%d %H:%M:%S') AZ | XENC deploy (local notebook smoke) | deleted /kaggle (staging: hard links to data/raw, the $SLUG bundle, artifacts/pubchem_blocks/8b181373709bfcbe, artifacts/pubchem_popularity/c1d1429c293bbf9a, artifacts/pubchem_popularity_split/9e71507dfb34b1e4, outputs/datasets/casmi-popularity-alias, the XENC overlay $XOV; plus /kaggle/working, outputs copied to $OUT) and /tmp/casmi_work (${sz:-absent}; the run's library work folder; regenerable)" >> $REPO/deletions.log
  log "cleanup: /kaggle and /tmp/casmi_work removed, disk $(free_gb) GB free"
}
trap cleanup EXIT
# ---- stage (hard links only)
mkdir -p $C $D/rdkit-2026-3-3-wheel /kaggle/working
for f in train.parquet test.parquet sample_submission.csv; do ln $REPO/data/raw/$f $C/$f; done
mkdir -p $D/$SLUG
for f in $BUNDLE/*; do
  [ "$(basename $f)" = dataset-metadata.json ] && continue   # the Kaggle CLI keeps it as metadata, not as a dataset file
  ln $f $D/$SLUG/
done
lnset() { local dst=$1 src=$2; shift 2; mkdir -p $dst; for f in "$@"; do ln $src/$f $dst/$f; done; }
lnset $D/casmi-pubchem-index $REPO/artifacts/pubchem_blocks/8b181373709bfcbe block_offsets.npy blocks.bin cid.npy mass.npy manifest.json
lnset $D/casmi-pubchem-popularity $REPO/artifacts/pubchem_popularity/c1d1429c293bbf9a keys.npy counts.npy index_counts.npy manifest.json
lnset $D/casmi-pubchem-popularity-split $REPO/artifacts/pubchem_popularity_split/9e71507dfb34b1e4 counts.npy manifest.json
lnset $D/casmi-popularity-alias $REPO/outputs/datasets/casmi-popularity-alias popularity_alias.parquet manifest.json
mkdir -p $D/$XSLUG
for f in $XOV/*; do
  [ "$(basename $f)" = dataset-metadata.json ] && continue
  ln $f $D/$XSLUG/
done
if [ -n "$CODE" ]; then
  mkdir -p $D/$CSLUG
  for f in $(realpath $CODE)/*; do
    [ "$(basename $f)" = dataset-metadata.json ] && continue
    if [ -d "$f" ]; then cp -al "$f" $D/$CSLUG/; else ln "$f" $D/$CSLUG/; fi
  done
fi
find $I -type f | sort > $OUT/staged_files.txt
log "staged $(wc -l < $OUT/staged_files.txt) files under $I (hard links), disk $(free_gb) GB free"
touch $OUT/.mark_before_run; sleep 1
# ---- run: 8 CPUs (taskset), the code's worker count 4 (Kaggle T4 machine: 4 vCPUs), memory guard 100 GB, 45 min cap
cd /kaggle/working
env CASMI_CPUS=4 NUMBA_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1 \
  $PY -u $REPO/scripts/probes/ext_v2/guard.py $OUT/guard.json 100 -- \
  timeout -k 60 45m taskset -c 0-7 $PY -u $K/nb_runner.py $NB $OUT/runner.json > $OUT/notebook.log 2>&1
rc=$?
cd $REPO
log "notebook run exit $rc ($(tail -1 $OUT/notebook.log | cut -c1-200))"
# ---- after the run: inputs untouched, outputs copied
find $I -newer $OUT/.mark_before_run | sort > $OUT/inputs_modified.txt
log "inputs modified during the run: $(wc -l < $OUT/inputs_modified.txt) (must be 0)"
ls -la /kaggle/working > $OUT/working_listing.txt
for f in submission.csv submission_diagnostics.csv submission_manifest.json gl_gate.csv gl_gate_arm_a_prime.csv gl_gate_arm_s.csv gl_gate_arm_s_w.csv xenc_rows.parquet; do
  [ -f /kaggle/working/$f ] && cp /kaggle/working/$f $OUT/$f
done
(cd /kaggle/working/_casmi_pkg && find . -name '*.py' -type f | sort | xargs sha256sum) > $OUT/embedded_pkg_sha256.txt 2>/dev/null
log "copied outputs: $(ls $OUT | tr '\n' ' ')"
echo $rc > $OUT/exit_code
exit $rc
