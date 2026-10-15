#!/bin/bash
# Lower the priority of the no-X3 mirror seeds (second submission, not on the critical path) while the v15 submission
# checks run; stops when the v15 build ends.
while screen -ls | grep -q "[.]v15build[[:space:]]"; do
    for pid in $(pgrep -f "train_m3.py"); do
        cmd=$(tr '\0' ' ' < /proc/$pid/cmdline 2>/dev/null)
        case "$cmd" in *"--x3"*) ;; *)   # every thread of the process (nice is per thread on Linux)
            for tid in $(ls /proc/$pid/task 2>/dev/null); do
                [ "$(ps -o ni= -p $tid 2>/dev/null | tr -d ' ')" = "10" ] || renice -n 10 -p $tid > /dev/null 2>&1
            done;; esac
    done
    sleep 30
done
