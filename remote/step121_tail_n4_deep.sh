#!/bin/bash
echo "=== size/mtime ==="
ls -la /mnt/data/projects/chap11/verl/logs/verl_n4.log
echo "=== vllm/graph/step lines ==="
grep -E 'vllm|VLLM|CUDA|graph|step:|Training Progress' /mnt/data/projects/chap11/verl/logs/verl_n4.log | tail -12
echo "=== raw tail ==="
tail -c 1500 /mnt/data/projects/chap11/verl/logs/verl_n4.log | tr '\r' '\n' | tail -10
echo "=== ps tree ==="
ps -o pid,ppid,stat,etime,cmd -p 345340,350577 2>/dev/null
