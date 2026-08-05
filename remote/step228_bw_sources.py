import time
import urllib.request

URLS = {
    "aliyun-mirror": "https://mirrors.aliyun.com/ubuntu/dists/jammy/InRelease",
    "aliyun-oss-test": "https://mirrors.aliyun.com/ubuntu-releases/22.04/ubuntu-22.04.5-desktop-amd64.iso",
    "tsinghua": "https://mirrors.tuna.tsinghua.edu.cn/ubuntu-releases/22.04/ubuntu-22.04.5-desktop-amd64.iso",
    "huaweicloud": "https://mirrors.huaweicloud.com/ubuntu-releases/22.04/ubuntu-22.04.5-desktop-amd64.iso",
    "modelscope-oss": "https://modelscope.cn/api/v1/models/Qwen/Qwen2.5-72B-Instruct-GPTQ-Int4/repo?Revision=master&FilePath=README.md",
}

for name, url in URLS.items():
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "curl/8"})
        r = urllib.request.urlopen(req, timeout=20)
        total, t0 = 0, time.time()
        while time.time() - t0 < 8:
            chunk = r.read(1 << 20)
            if not chunk:
                break
            total += len(chunk)
        dt = time.time() - t0
        print(f"{name}: {total/1e6:.1f} MB in {dt:.1f}s -> {total/1e6/dt:.2f} MB/s", flush=True)
        r.close()
    except Exception as e:
        print(f"{name}: ERR {str(e)[:80]}", flush=True)
