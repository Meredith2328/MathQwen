#!/bin/bash
set -e
cd /mnt/data/projects/chap11
TS=$(date +%Y%m%d_%H%M)
OUT=/mnt/data/backup_chap11_${TS}.tar.gz
tar czf "$OUT" \
  agent_math/models \
  agent/models \
  agent_math/data \
  agent/data \
  results \
  /mnt/data/scripts/step3*.py /mnt/data/scripts/step4*.py /mnt/data/scripts/step400*.py \
  /mnt/data/scripts/step401*.sh /mnt/data/scripts/step406*.sh /mnt/data/scripts/step407*.sh \
  /mnt/data/scripts/step408*.sh /mnt/data/scripts/step409*.py /mnt/data/scripts/step410*.sh \
  /mnt/data/scripts/step411*.sh \
  README.md EXPERIMENTS.md 2>/dev/null || true
echo BACKUP=$OUT
ls -lh "$OUT"
