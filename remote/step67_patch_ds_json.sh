#!/bin/bash
/mnt/data/miniconda3/bin/python - <<'PY'
import json
p = "/mnt/data/projects/chap11/results/deepspeed/baseline_zero2.json"
d = json.load(open(p))
e = json.load(open("/mnt/data/projects/chap11/results/deepspeed/baseline_zero2_eval.json"))
d["metrics"] = {
    "eval_accuracy": e["accuracy"],
    "eval_avg_reward": e["avg_reward"],
    "eval_avg_response_length": e["avg_response_length"],
    "eval_num_samples": e["num_samples"],
}
d["config"] = {
    "model": "Qwen/Qwen3-0.6B", "samples": 500, "epochs": 3,
    "per_device_batch": 16, "num_generations": 8, "lr": 1e-6, "beta": 0.001,
    "max_completion_length": 512, "lora_r": 16, "lora_alpha": 32,
    "bf16": True, "distributed": "DeepSpeed ZeRO-2, 2 GPUs",
    "reward": "accuracy", "steps": 375,
}
json.dump(d, open(p, "w"), ensure_ascii=False, indent=2)
print("patched", p)
print(json.dumps(d["metrics"]))
PY
