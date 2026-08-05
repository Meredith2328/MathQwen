#!/bin/bash
ps -o pid,stat,pcpu,time,etime,cmd -p 99174,99175,99140 2>/dev/null | head -6
echo '--- all megatron procs ---'
ps aux | grep 'train_rl.py' | grep -v grep | head -8
