#!/bin/bash
source /mnt/data/scripts/env.sh
ROOT=/mnt/data/projects/chap11/original/output
bash /mnt/data/scripts/step38_eval_one.sh quick_sft $ROOT/quick_test/sft
bash /mnt/data/scripts/step38_eval_one.sh quick_grpo $ROOT/quick_test/grpo
bash /mnt/data/scripts/step38_eval_one.sh pipeline_sft $ROOT/pipeline/sft_model
bash /mnt/data/scripts/step38_eval_one.sh pipeline_grpo $ROOT/pipeline/grpo_model
