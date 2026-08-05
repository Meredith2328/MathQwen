#!/bin/bash
for f in /tmp/env_dump/*; do
  echo "== $f =="
  wc -l "$f"
done
echo "--- env_ha head ---"
head -5 /tmp/env_dump/env_ha.txt 2>/dev/null
