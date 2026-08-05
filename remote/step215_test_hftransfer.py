import os
import time

os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
os.environ.pop("HF_HUB_DISABLE_XET", None)
os.environ["HF_XET_HIGH_PERFORMANCE"] = "1"
from huggingface_hub import hf_hub_download

os.makedirs("/home/ubuntu/hf_speedtest", exist_ok=True)
t0 = time.time()
p = hf_hub_download(
    repo_id="unsloth/Qwen2.5-72B-Instruct-bnb-4bit",
    filename="model-00001-of-00009.safetensors",
    local_dir="/home/ubuntu/hf_speedtest",
)
dt = time.time() - t0
size = os.path.getsize(p) / 1e9
print(f"downloaded {size:.2f} GB in {dt:.0f}s -> {size / dt * 1000:.1f} MB/s", flush=True)
