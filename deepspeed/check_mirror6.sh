#!/bin/bash
echo "== hf-mirror.com =="
curl -s -m 12 -o /dev/null -w '  rate %{speed_download}B/s code %{http_code}\n' "https://hf-mirror.com/Qwen/Qwen3-0.6B/resolve/main/config.json"
echo "== hf-mirror resolve test (big file 3s) =="
curl -s -m 5 -o /dev/null -w '  rate %{speed_download}B/s bytes %{size_download} code %{http_code}\n' "https://hf-mirror.com/Qwen/Qwen3-0.6B/resolve/main/model.safetensors.index.json"
