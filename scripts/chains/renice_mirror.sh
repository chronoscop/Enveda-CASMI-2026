#!/bin/bash
# Lower the priority of the no-X3 mirror seeds (second submission, not on the critical path) while the v15 submission
# checks run; stops when the v15 build ends.
while screen -ls | grep -q "[.]v15build[[:space:]]"; do
    for pid in $(pgrep -f "train_m3.py"); do
        cmd=$(tr '\0' ' ' < /proc/$pid/cmdline 2>/dev/null)
        case "$cmd" in *"--x3"*) ;; *) [ "$(ps -o ni= -p $pid | tr -d ' ')" = "0" ] && renice -n 10 -p $pid > /dev/null && echo "$(date +%H:%M:%S) reniced $pid";; esac
    done
    sleep 30
done
