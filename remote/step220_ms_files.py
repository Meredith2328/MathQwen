import json
import time
import urllib.request

def get(url):
    req = urllib.request.Request(url, headers={"User-Agent": "curl/8"})
    return urllib.request.urlopen(req, timeout=30).read()

for repo in ["Qwen/Qwen2.5-72B-Instruct-GPTQ-Int4", "unsloth/Qwen2.5-72B-Instruct-bnb-4bit"]:
    try:
        data = json.loads(get(f"https://modelscope.cn/api/v1/models/{repo}/repo/files?Revision=master"))
        files = [f["Path"] for f in data.get("Data", {}).get("Files", [])]
        saf = [f for f in files if f.endswith(".safetensors")]
        print(repo, "files:", len(files), "saf:", len(saf))
        for f in saf[:2]:
            print("  ", f)
    except Exception as e:
        print(repo, "ERR", str(e)[:150])

# test a direct download URL with the correct path
try:
    url = "https://modelscope.cn/api/v1/models/Qwen/Qwen2.5-72B-Instruct-GPTQ-Int4/repo?Revision=master&FilePath=model-00001-of-00009.safetensors"
    req = urllib.request.Request(url, headers={"User-Agent": "curl/8"})
    r = urllib.request.urlopen(req, timeout=30)
    total, t0 = 0, time.time()
    while time.time() - t0 < 12:
        chunk = r.read(1 << 20)
        if not chunk:
            break
        total += len(chunk)
    dt = time.time() - t0
    print(f"download speed: {total/1e6:.1f} MB in {dt:.1f}s -> {total/1e6/dt:.1f} MB/s")
except Exception as e:
    print("speed test ERR", str(e)[:150])
