#!/bin/bash
# Phase 1: once the fold-0 training chain (screen p1) has ended, probe every saved epoch of R0 and R1 on PubChem lists
# against the current big-GNN fold-0 model (runs/fwd_20261011T101809Z).
cd /root/Enveda-CASMI-2026 || exit 1
source .venv/bin/activate
while screen -ls | grep -q "[.]p1[[:space:]]"; do sleep 30; done
R0=$(grep -m1 "Run directory" runs/logs/p1_r0.log | awk '{print $3}')
R1=$(grep -m1 "Run directory" runs/logs/p1_r1.log | awk '{print $3}')
python -u scripts/probes/forward_epochs.py --base runs/fwd_20261011T101809Z --runs $R0 $R1 > runs/logs/p1_probe.log 2>&1
