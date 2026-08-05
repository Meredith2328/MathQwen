#!/bin/bash
ps aux | grep -E 'train_grpo|train_rl|main_ppo' | grep -v grep | head -8
echo '--- lock files ---'
ls -la /mnt/data/locks/
echo '--- lock holders ---'
for f in /mnt/data/locks/*.lock; do
  echo "== $f"
  fuser "$f" 2>&1 | head -2
done
