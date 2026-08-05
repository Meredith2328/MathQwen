import json
import urllib.request

def get(url):
    req = urllib.request.Request(url, headers={"User-Agent": "curl/8"})
    return urllib.request.urlopen(req, timeout=30).read()

data = json.loads(get("https://modelscope.cn/api/v1/models/unsloth/Qwen2.5-72B-Instruct-bnb-4bit/repo/files?Revision=master"))
files = data.get("Data", {}).get("Files", [])
print("keys of first file:", list(files[0].keys()))
print(json.dumps(files[0], indent=1)[:800])
print(json.dumps(data.get("Data", {}).keys()))
