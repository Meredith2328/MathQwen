import time
import urllib.request

URLS = {
    "hf-direct-xet": "https://huggingface.co/unsloth/Qwen2.5-72B-Instruct-bnb-4bit/resolve/main/model-00001-of-00009.safetensors",
    "aliyun-largedeb": "https://mirrors.aliyun.com/deepin/pool/main/l/linux/linux-image-6.1.0-18-amd64_6.1.76-1_amd64.deb",
    "aliyun-ubuntu-iso": "https://mirrors.aliyun.com/ubuntu-cdimage/releases/22.04/release/ubuntu-22.04.5-live-server-amd64.iso",
}

for name, url in URLS.items():
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "curl/8", "Accept": "*/*"})
        r = urllib.request.urlopen(req, timeout=25)
        total, t0 = 0, time.time()
        while time.time() - t0 < 15:
            chunk = r.read(1 << 20)
            if not chunk:
                break
            total += len(chunk)
        dt = time.time() - t0
        print(f"{name}: {total/1e6:.1f} MB in {dt:.1f}s -> {total/1e6/dt:.2f} MB/s", flush=True)
        r.close()
    except Exception as e:
        print(f"{name}: ERR {str(e)[:90]}", flush=True)
