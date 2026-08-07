#!/bin/bash
# Snapshot MultiApp-Agent artifacts (data, scripts, results, adapters) to a tar.
set -u
cd /mnt/data/projects/chap11
TS=$(date +%Y%m%d_%H%M%S)
OUT=/mnt/data/backups/ma_bench_${TS}.tar.gz
mkdir -p /mnt/data/backups
tar -czf "$OUT" \
  ma_bench/data ma_bench/results ma_bench/analysis 2>/dev/null \
  ma_bench/models/ma_sft 2>/dev/null \
  ma_bench/models/ma_grpo 2>/dev/null \
  logs/sft_ma.log logs/grpo_ma.log 2>/dev/null
ls -lh "$OUT"
echo MA_BACKUP_OK "$OUT"
