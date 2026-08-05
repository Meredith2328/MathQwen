#!/bin/bash
# Watchdog: kill a hung megatron training run (no log progress for 10 min).
LOG=/mnt/data/projects/chap11/megatron/logs/canonical.log
while true; do
  if pgrep -f 'train_rl.py' > /dev/null; then
    MT=$(stat -c %Y "$LOG" 2>/dev/null || echo 0)
    NOW=$(date +%s)
    if [ $((NOW - MT)) -gt 600 ]; then
      echo "$(date) WATCHDOG: canonical log stale $(($NOW - $MT))s, killing train_rl" >> /mnt/data/logs/meg_watchdog.log
      pkill -f 'train_rl.py'
    fi
  fi
  sleep 300
done
