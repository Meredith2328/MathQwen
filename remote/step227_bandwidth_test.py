import concurrent.futures
import threading
import time
import urllib.request

URLS = [
    "https://hf-mirror.com/unsloth/Qwen2.5-72B-Instruct-bnb-4bit/resolve/main/model-0000%d-of-00009.safetensors" % i
    for i in range(1, 9)
]

totals = {}
lock = threading.Lock()

def dl(url, idx):
    req = urllib.request.Request(url, headers={"User-Agent": "curl/8"})
    r = urllib.request.urlopen(req, timeout=25)
    total = 0
    t0 = time.time()
    while time.time() - t0 < 20:
        chunk = r.read(1 << 20)
        if not chunk:
            break
        total += len(chunk)
    r.close()
    with lock:
        totals[idx] = total

t0 = time.time()
with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
    fs = [ex.submit(dl, u, i) for i, u in enumerate(URLS)]
    concurrent.futures.wait(fs, timeout=30)
dt = time.time() - t0
agg = sum(totals.values()) / 1e6
print(f"aggregate {agg:.1f} MB in {dt:.1f}s -> {agg/dt:.1f} MB/s")
print("per-conn:", {k: round(v/1e6/dt, 1) for k, v in totals.items()})
