#!/bin/bash
# FFADD appendix A: control-flow test of ffadd_chain.sh (sourced with FFADD_SOURCE_ONLY=1; GPU / training / scoring / checks stubbed;
# sandbox paths for P, S2, the lock, the priority file and the piece caches; nothing outside the sandbox is written).
#   bash scripts/probes/ffadd/test_chain_stub.sh <empty sandbox dir> normal|resume|recipe|deadline|relaunch
# Control-flow test of ffadd_chain.sh with stubbed GPU / training / scoring commands in a sandbox.
# $1 = sandbox dir, $2 = scenario (normal | recipe | deadline | resume)
SB=$1; SCEN=$2
export FFADD_SOURCE_ONLY=1
source /root/wt-ffadd/scripts/probes/ffadd/ffadd_chain.sh
unset FFADD_SOURCE_ONLY
P=$SB/P; S2=$SB/S2; LOCK=$SB/lock; PRIO=$SB/prio; CACHE_DIR=$SB/caches; POLL=1
DEADLINE_UTC=$(date -u -d '+1 hour' +%FT%TZ)
[ "$SCEN" = deadline ] && DEADLINE_UTC=$(date -u -d '+8 seconds' +%FT%TZ)
sleep() { command sleep 0.1; }
del_note() { printf '%s TEST deleted %s (%s)\n' "$(date -u +%FT%TZ)" "$1" "$2" >> $SB/deletions.log; }
pins_ok() { echo "pins ok (stub)"; }
gpu_used_mib() { echo 0; }
run_train() {
  local k=$1 lg=$2 rd=$3
  (
    if [ -z "$rd" ]; then
      rd=$P/runs/ffwd_fake_f${k}_$RANDOM; mkdir -p $rd
      python3 -c "import json,sys; c=json.load(open(sys.argv[1])); c['fold']=int(sys.argv[3]); c['git_dirty']=True
if sys.argv[4]=='recipe' and int(sys.argv[3])==3: c['lr']=0.002
json.dump(c, open(sys.argv[2],'w'))" $FFLEN_CFG $rd/config.json $k $SCEN
      echo "Run directory: $rd"; start=0
    else
      echo "Resumed"; start=$(python3 -c "import json,sys; print(sum(1 for e in json.load(open(sys.argv[1])) if e['epoch']>=0))" $rd/history.json)
    fi
    echo "x" > $CACHE_DIR/5af2c82e445b5e69_newcache_f$k.npz
    stop=24; [ "$SCEN" = resume ] && [ $k = 2 ] && [ $start = 0 ] && stop=10
    python3 -c "import json,sys; s,e=int(sys.argv[2]),int(sys.argv[3]); h=[{'epoch':-1,'dev_mrr':.4,'dev_nll':6}]+[{'epoch':i,'dev_mrr':.8+i/1000,'dev_nll':3.3-i/100} for i in range(e)]; json.dump(h, open(sys.argv[1],'w'))" $rd/history.json $start $stop
    echo "best $k" > $rd/best.pt; echo "last" > $rd/last.pt
    command sleep 1
    [ $stop -lt 24 ] && { echo "crash"; exit 1; }
    echo "Total 0.1 min"
  ) > $lg 2>&1 &
}
run_score() {
  local k=$1 rd=$2 out=$3 lg=$4; shift 4
  mkdir -p $out; echo "scores" > $out/scores.parquet
  python3 -c "import json,sys,hashlib; json.dump({'weights_sha256': hashlib.sha256(open(sys.argv[2],'rb').read()).hexdigest()}, open(sys.argv[1],'w'))" $out/config.json $rd/best.pt
  echo "[ 1s] done: 10 rows, non-finite ll 0 (args $*)" > $lg
}
run_gate_check() {
  python3 -c "import json,sys,hashlib; json.dump({'pass': True, 'gate_sha256': hashlib.sha256(open(sys.argv[2],'rb').read()).hexdigest()}, open(sys.argv[1],'w'))" $P/gate/gate.json $HERE/gate_ff.py
  printf 'fold 1: stub\nGATE PASS\n' > $1
}
run_check() {
  python3 -c "import json,sys,hashlib,os; json.dump({'pass': True, 'run': os.path.realpath(sys.argv[2]), 'best_pt_sha256': hashlib.sha256(open(sys.argv[3],'rb').read()).hexdigest()}, open(sys.argv[1],'w'))" $2/check.json $3 $3/best.pt
  echo "fold $1: CHECK PASS (stub)"
}
if [ "$SCEN" != relaunch ]; then
mkdir -p $P/gate $S2/logs $CACHE_DIR
head -c 4958 /dev/zero | tr '\0' 'x' > $P/registration.md
( command sleep 9; printf '\n## 附录 A test %s\n' "$(sha256sum $HERE/ffadd_chain.sh | cut -d' ' -f1)" >> $P/registration.md; sha256sum $P/registration.md > $P/registration.sha256 ) &
cp /root/Enveda-CASMI-2026/runs/probes/ffadd/gate/prep_cpu.json $P/gate/
echo "x" > $CACHE_DIR/5af2c82e445b5e69_c78c42e424a367c6.npz
bash -c 'exec -a s2_train.sh sleep 6' &
echo $! > $S2/logs/train2.pid
( command sleep 3; echo "RANKS_DONE test" > $S2/RANKS_DONE ) &
else
touch $PRIO; ( command sleep 3; rm -f $PRIO ) &
fi
main
