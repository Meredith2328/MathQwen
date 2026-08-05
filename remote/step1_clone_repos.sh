#!/bin/bash
set -x
mkdir -p /mnt/data/projects/chap11/{original,deepspeed,megatron,verl,common,results}
cd /mnt/data/projects

clone_one() {
  local repo=$1; local dir=$2
  if [ -d "$dir/.git" ]; then echo "$dir already cloned"; return 0; fi
  for i in 1 2 3 4; do
    echo "attempt $i: $repo"
    if git clone --depth 1 "https://github.com/$repo.git" "$dir" > /tmp/clone_$dir.log 2>&1; then
      echo "$dir cloned OK"
      return 0
    fi
    echo "git failed (attempt $i): $(tail -1 /tmp/clone_$dir.log)"
    if [ -d "$dir" ]; then rm -rf "$dir"; fi
    sleep 5
  done
  echo "$dir CLONE FAILED"
  return 1
}

clone_one NVIDIA-NeMo/Megatron-Bridge Megatron-Bridge &
clone_one verl-project/verl verl &
clone_one NVIDIA/Megatron-LM Megatron-LM &
wait
echo "=== clones done ==="
ls -d /mnt/data/projects/*/
