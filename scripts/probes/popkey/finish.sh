#!/bin/bash
# POPKEY: when every fold's re-scoring is written, check the equivalence gates E1, E2, E3, E5 (decisions.md), then build the
# constructions (E4 inside) and read them; a failed gate stops before any difference is computed
P=/root/Enveda-CASMI-2026/runs/probes/popkey
until [ -f $P/scores/f0/checks.json ] && [ -f $P/scores/f1/checks.json ] && [ -f $P/scores/f2/checks.json ] && [ -f $P/scores/f3/checks.json ] \
      && [ -f $P/scores/f4/checks.json ] && [ -f $P/scores/v/checks.json ]; do
  if grep -q "exit [1-9]" $P/logs/lanes.log 2>/dev/null; then echo "a fold failed"; exit 1; fi
  sleep 20
done
/root/Enveda-CASMI-2026/.venv/bin/python -I - <<'PY' || { echo "gates failed"; exit 1; }
import json, sys
P = "/root/Enveda-CASMI-2026/runs/probes/popkey/scores"
bad = []
for k in range(5):
    c = json.load(open(f"{P}/f{k}/checks.json"))
    if not (c["E1_base_equal"] and c["E1_C_equal"]): bad.append(f"E1 fold {k}")
    if c["E3_max"] > 1e-4: bad.append(f"E3 fold {k}: {c['E3_max']}")
    if k == 0 and not c["E2_all_equal"]: bad.append("E2 fold 0")
v = json.load(open(f"{P}/v/checks.json"))
if not (v["same_rows"] and v["E1_equal"] and v["E5_all_equal"]): bad.append("V: rows / E1 / E5")
print("gates:", "pass" if not bad else bad)
sys.exit(1 if bad else 0)
PY
cd /root/wt-popkey || exit 1
/root/Enveda-CASMI-2026/.venv/bin/python -I scripts/probes/popkey/build.py > $P/logs/build.log 2>&1 || { echo "build failed"; exit 1; }
/root/Enveda-CASMI-2026/.venv/bin/python -I scripts/probes/popkey/read.py > $P/logs/read.log 2>&1 || { echo "read failed"; exit 1; }
echo finished
