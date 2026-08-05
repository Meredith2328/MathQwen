import time
import urllib.request

urls = [
    "https://modelscope.cn/models/Qwen/Qwen2.5-72B-Instruct-GPTQ-Int4/resolve/master/model-00001-of-00009.safetensors",
    "https://www.modelscope.cn/models/Qwen/Qwen2.5-72B-Instruct-GPTQ-Int4/resolve/master/model-00001-of-00009.safetensors",
]
for url in urls:
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "curl/8"})
        r = urllib.request.urlopen(req, timeout=30)
        total, t0 = 0, time.time()
        while time.time() - t0 < 12:
            chunk = r.read(1 << 20)
            if not chunk:
                break
            total += len(chunk)
        dt = time.time() - t0
        print(f"{url[:60]}... {total/1e6:.1f} MB in {dt:.1f}s -> {total/1e6/dt:.1f} MB/s", flush=True)
        r.close()
    except Exception as e:
        print(f"{url[:60]}... ERR {str(e)[:120]}", flush=True)
