import importlib
import subprocess

for mod in ["vllm", "flash_attn", "trl", "peft", "torch", "transformers"]:
    try:
        m = importlib.import_module(mod)
        print(mod, getattr(m, "__version__", "?"))
    except Exception as e:
        print(mod, "MISSING", e)

print("--- nvidia-smi ---")
print(subprocess.run(
    ["nvidia-smi", "--query-gpu=index,clocks.sm,clocks.max.sm,power.draw,power.limit,temperature.gpu",
     "--format=csv,noheader"], capture_output=True, text=True
).stdout)
