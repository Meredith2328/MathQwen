#!/bin/bash
/mnt/data/envs/ds/bin/python -m py_compile /mnt/data/scripts/step209_qlora_train.py /mnt/data/scripts/step212_qlora_eval.py && echo COMPILE_OK
/mnt/data/envs/ds/bin/python - <<'PY'
from trl import SFTTrainer
import inspect
sig = inspect.signature(SFTTrainer.__init__)
for p in ["dataset_text_field", "packing", "max_seq_length", "peft_config"]:
    print(p, p in sig.parameters)
PY
