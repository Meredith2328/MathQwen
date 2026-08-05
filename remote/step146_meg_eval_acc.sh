#!/bin/bash
for e in meg_g4 meg_g16 meg_beta0 meg_beta01 meg_lr5e6 meg2_canonical meg2_smoke meg2_g4 meg2_g16 meg2_beta0 meg2_beta01 meg2_lr5e6; do
  f=/mnt/data/projects/chap11/results/megatron/${e}_eval.json
  if [ -f "$f" ]; then
    python3 -c 'import json,sys; d=json.load(open(sys.argv[1])); print(sys.argv[2], "acc", d["accuracy"], "n", d["num_samples"], "len", d["avg_response_length"])' "$f" "$e"
  fi
done
