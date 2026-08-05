#!/bin/bash
WHEEL="nvidia_cudnn_cu12-9.7.1.26-py3-none-manylinux_2_27_x86_64.whl"
for base in \
  "https://mirrors.aliyun.com/pytorch-wheels/cu128" \
  "https://mirrors.huaweicloud.com/pytorch-wheels/cu128" \
  "https://mirror.nju.edu.cn/pytorch-wheels/cu128" \
  "https://mirrors.bfsu.edu.cn/pytorch-wheels/cu128" ; do
  echo "== $base"
  curl -s -m 10 -o /dev/null -w '  rate %{speed_download}B/s bytes %{size_download} code %{http_code}\n' "$base/$WHEEL"
done
echo "== HF hub reachability =="
curl -s -m 10 -o /dev/null -w '  hf.co rate %{speed_download}B/s code %{http_code}\n' "https://huggingface.co/Qwen/Qwen3-0.6B/resolve/main/config.json"
echo "== pypi tuna =="
curl -s -m 10 -o /dev/null -w '  tuna rate %{speed_download}B/s code %{http_code}\n' "https://pypi.tuna.tsinghua.edu.cn/simple/trl/"
