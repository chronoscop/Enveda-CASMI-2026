#!/bin/bash
# S_g8 smoke (nothing of S_g7's / S_g5's runs is touched; ~5 min; RSS < 6 GB; GPU only under a free /tmp/casmi_gpu.lock and no
# priority file, else the GPU part is skipped and recorded as such):
#   1. selftest_c8.py (G-c8 known answers on NNRREG2's fold-0 networks; the tree copy + manifest + byte-flip / missing-file controls)
#   2. per case (smoke8a = case a layout, 91 features; smoke8b = case b, 85): smoke_tables8.py stand-in tables (first ~300k rows per fold
#      of S_g5's disk copies; case a + fwd48_* := fwd_* stand-in columns), then the driver's OWN network command (s8_train.sh net_cmd:
#      the R3 trainer and arguments) with three smoke overrides appended - --seeds 0 --folds 0 --epochs 1 - for M2 and C (C on the
#      stand-in C dumps), under flock -n /tmp/casmi_gpu.lock; then gate_c8.net_check on the four runs with smoke_allow = {epochs}
#   3. build_s8a.py / build_s8b.py --stage check on the real tags (groups registered on <run>/models, G-c7 / G-c5 replaced by G-c8,
#      S_g5's archive never a write target)
# Output: runs/probes/sg8/prep/smoke8.json and runs/probes/sg8/prep/smoke8.log
cd /root/Enveda-CASMI-2026 || exit 1
H=/root/wt-sg8/scripts/probes/sg8; PY=.venv/bin/python; O=runs/probes/sg8/prep; mkdir -p $O
LOG=$O/smoke8.log
say() { echo "[$(date -u +%FT%TZ) | $(TZ=America/Phoenix date '+%m-%d %H:%M:%S') AZ] $*" | tee -a $LOG; }
say "smoke start (sg8 $(git -C $H rev-parse --short HEAD))"
$PY -I $H/selftest_c8.py >> $LOG 2>&1; say "selftest_c8 rc=$?"
TRAINER=$(grep -m1 '^TRAINER=' $H/s8_train.sh | cut -d= -f2); RECIPE_ARGS=$(grep -m1 '^RECIPE_ARGS=' $H/s8_train.sh | cut -d'"' -f2)
M1=runs/m1_20261011T042236Z; CHECKW=runs/probes/hot_c/hot_C_s0/weights.parquet
for TAG in smoke8a smoke8b; do
  S=runs/probes/sg8/cv/$TAG; SHM=/dev/shm/casmi_sg8/$TAG; rm -rf $S $SHM; mkdir -p $S/logs
  $PY -I $H/smoke_tables8.py --tag $TAG --rows 300000 >> $LOG 2>&1; say "$TAG stand-in tables rc=$?"
  BASE=$(echo $SHM/inputs/base_f{0,1,2,3,4}/inputs.parquet | tr ' ' ',')
  CDS=$(echo $SHM/c_dumps/C_f{0,1,2,3,4}/inputs.parquet | tr ' ' ',')
  CDR=$(echo runs/repro_x17c/C_f{0,1,2,3,4}/inputs.parquet | tr ' ' ',')
  if [ $TAG = smoke8a ]; then HOT=runs/probes/sg7/cv/s2/hot91/m3_20261025T063530Z,runs/probes/sg7/cv/s2/hot91/m3_20261025T092355Z,runs/probes/sg7/cv/s2/hot91/m3_20261025T130019Z
  else HOT=runs/probes/ffadd/s2/hot85/m3_20261025T063530Z,runs/probes/ffadd/s2/hot85/m3_20261025T092355Z,runs/probes/ffadd/s2/hot85/m3_20261025T130019Z; fi
  for T in M2 C; do
    CDU=$CDR; [ $T = C ] && CDU=$CDS
    CMD="env OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 PYTHONPATH=/root/Enveda-CASMI-2026/src PYTHONDONTWRITEBYTECODE=1 /root/Enveda-CASMI-2026/.venv/bin/python -u $TRAINER --table $T --seeds 0,1,2 --folds 0,1,2,3,4 $RECIPE_ARGS --hot-runs $HOT --m1-run $M1 --base-dumps $BASE --c-dumps $CDU --check-weights $CHECKW --out-root $S/models/nets --seeds 0 --folds 0 --epochs 1"
    if [ -e /tmp/casmi_gpu_priority ]; then say "$TAG $T: priority file present ($(head -c 120 /tmp/casmi_gpu_priority)): GPU part skipped"; continue; fi
    echo "[smoke] nets $T: command: $CMD" >> $S/logs/train8_smoke.log
    flock -n /tmp/casmi_gpu.lock -c "$CMD" >> $S/logs/nets_$T.log 2>&1; rc=$?
    say "$TAG nets $T (1 epoch, fold 0, seed 0; GPU lock -n) rc=$rc; $(grep -c 'best dev' $S/logs/nets_$T.log) fold models; $(grep -m1 'peak RSS' $S/logs/nets_$T.log | cut -c1-120)"
  done
done
$PY -I - << 'PYEOF' >> $LOG 2>&1
import json, sys
sys.path.insert(0, "/root/wt-sg8/scripts/probes/sg8")
import g8c as Q, gate_c8 as G
out = {"selftest_c8": json.load(open(Q.ROOT / "runs/probes/sg8/prep/selftest_c8.json")).get("pass")}
for tag in ("smoke8a", "smoke8b"):
    ctx = Q.Ctx8(tag)
    log_text = "".join(p.read_text() for p in sorted(ctx.logs.glob("train8*.log"))) if ctx.logs.is_dir() else ""
    r = {}
    for run in ("M2_s0", "C_s0"):
        d = ctx.nets / run
        if not (d / "config.json").is_file():
            r[run] = {"trained": False}
            continue
        v = G.net_check(ctx, d, [0], log_text, smoke_allow=("epochs",))
        failing = [k for k in ("features_ok", "hot_runs_ok", "dumps_ok", "folds_trained", "flag_columns_ok") if not v[k]]
        failing += [f"command_line.{k}" for k, x in v["command_line"].items() if not x]
        if not v["recipe"]["values_ok"]:
            failing.append("recipe")
        extra = sorted(set(v["differing_keys_vs_s5"]) - ({"dumps"} | set(Q.RECIPE_WANT) | {"epochs"} | ({"features", "hot_runs", "flag_columns"} if ctx.case == "a" else set())))
        cfg = json.load(open(d / "config.json"))
        r[run] = {"trained": True, "pass_with_smoke_allow": v["pass"], "differing_keys_vs_s5": v["differing_keys_vs_s5"], "keys_outside_allowed": extra,
                  "recipe_got": v["recipe"]["got"], "epochs": cfg.get("epochs"), "n_features": len(cfg.get("features", [])),
                  "failing_conditions": failing,
                  "expected_failing (smoke stand-ins)": ["dumps_ok"] if run.startswith("C") else [],
                  "as_expected": bool(sorted(failing) == (["dumps_ok"] if run.startswith("C") else []) and not extra and v["recipe"]["values_ok"]),
                  "vs_s7": v.get("vs_s7")}
    out[tag] = r
out["pass"] = bool(out["selftest_c8"] and all(v.get("as_expected") for t in ("smoke8a", "smoke8b") for v in out[t].values() if v.get("trained")))
out["gpu_runs"] = sum(v.get("trained", False) for t in ("smoke8a", "smoke8b") for v in out[t].values())
json.dump(out, open(Q.ROOT / "runs/probes/sg8/prep/smoke8.json", "w"), indent=1, default=str)
print(json.dumps({"pass": out["pass"], "gpu_runs": out["gpu_runs"]}))
PYEOF
say "G-c8 on the smoke networks: $(tail -1 $LOG)"
for b in a b; do timeout 600 env OMP_NUM_THREADS=4 $PY -I $H/build_s8$b.py --tag s3$b --stage check > $O/build_s8${b}_check.json 2>> $LOG; say "build_s8$b --stage check rc=$?"; done
say "SMOKE8_END"
