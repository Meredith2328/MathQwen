import json
import time
import urllib.request

def get(url):
    req = urllib.request.Request(url, headers={"User-Agent": "curl/8"})
    return urllib.request.urlopen(req, timeout=30).read()

data = json.loads(get("https://modelscope.cn/api/v1/models/unsloth/Qwen2.5-72B-Instruct-bnb-4bit/repo/files?Revision=master"))
files = data.get("Data", {}).get("Files", [])
saf = [f for f in files if f["Name"].endswith(".safetensors")]
f0 = saf[0]
print("shard:", f0["Name"], "rev:", f0["Revision"], "size:", f0["Size"])

for base in [
    f"https://modelscope.cn/models/unsloth/Qwen2.5-72B-Instruct-bnb-4bit/resolve/{f0['Revision']}/{f0['Path']}",
    f"https://www.modelscope.cn/models/unsloth/Qwen2.5-72B-Instruct-bnb-4bit/resolve/master/{f0['Path']}",
]:
    try:
        req = urllib.request.Request(base, headers={"User-Agent": "curl/8"})
        r = urllib.request.urlopen(req, timeout=30)
        print("URL OK:", base[:90])
        total, t0 = 0, time.time()
        while time.time() - t0 < 12:
            chunk = r.read(1 << 20)
            if not chunk:
                break
            total += len(chunk)
        dt = time.time() - t0
        print(f"  speed: {total/1e6:.1f} MB in {dt:.1f}s -> {total/1e6/dt:.1f} MB/s", flush=True)
        r.close()
        break
    except Exception as e:
        print("URL ERR:", base[:90], str(e)[:100], flush=True)
