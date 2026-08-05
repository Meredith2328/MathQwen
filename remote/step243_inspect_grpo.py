from trl import GRPOTrainer, GRPOConfig
import inspect

print("GRPOTrainer params:")
print(list(inspect.signature(GRPOTrainer.__init__).parameters.keys()))
print()
print("GRPOConfig fields (subset):")
from dataclasses import fields
fs = fields(GRPOConfig)
for f in fs:
    if f.name in ["num_generations", "max_completion_length", "beta", "learning_rate", "per_device_train_batch_size", "gradient_accumulation_steps", "max_steps", "logging_steps", "bf16", "gradient_checkpointing", "optim", "reward_weights", "temperature", "use_vllm", "vllm_device", "vllm_gpu_memory_utilization"]:
        print(" ", f.name)
print()
print("reward funcs signature example:")
import trl.trainer.grpo_trainer as g
src = inspect.getsource(g)
print("use_vllm" in src, "reward_funcs" in src)
