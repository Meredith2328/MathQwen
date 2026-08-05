#!/bin/bash
# Direct, resumable, parallel wheel downloads (Aliyun pytorch-wheels cu128
# + Tsinghua PyPI for pure-python deps), then offline pip install.
set -u
INDEX="https://mirrors.aliyun.com/pytorch-wheels/cu128"
TUNA="https://pypi.tuna.tsinghua.edu.cn/simple"
WHEELS=/mnt/data/wheels
mkdir -p "$WHEELS"

pick() {  # pick <base_url> <pkg> [extra_grep] -> prints latest suitable wheel URL
  local base="$1" pkg="$2" extra="${3:-}"
  local page
  page=$(curl -s -m 30 "$base/$pkg/")
  if echo "$page" | grep -q 'href="[^"]*\.whl"'; then
    # PEP 503 style
    echo "$page" | grep -oE 'href="[^"]+\.whl"' | sed 's/href="//;s/"$//' \
      | grep -E "$extra" | sort -V | tail -1
  else
    # plain directory listing style
    echo "$page" | grep -oE '[A-Za-z0-9._%+~/-]+\.whl' | sort -u \
      | grep -E "$extra" | sort -V | tail -1
  fi
}

absurl() {  # absurl <base> <pkg> <href> -> absolute url
  local base="$1" pkg="$2" href="$3"
  case "$href" in
    http*) echo "$href" ;;
    /*) echo "https://$(echo "$base" | cut -d/ -f3)$href" ;;
    *) echo "$base/$pkg/$href" ;;
  esac
}

echo "=== resolving wheel list $(date) ==="
: > /mnt/data/wheels/list.txt

# --- torch itself (resumable) ---
echo "$INDEX/torch-2.7.1%2Bcu128-cp310-cp310-manylinux_2_28_x86_64.whl" >> /mnt/data/wheels/list.txt

# --- nvidia packages (latest suitable on the cu128 channel) ---
for pkg in nvidia-cuda-nvrtc-cu12 nvidia-cuda-runtime-cu12 nvidia-cuda-cupti-cu12 \
           nvidia-cudnn-cu12 nvidia-cublas-cu12 nvidia-cufft-cu12 nvidia-curand-cu12 \
           nvidia-cusolver-cu12 nvidia-cusparse-cu12 nvidia-nccl-cu12 \
           nvidia-nvjitlink-cu12 nvidia-nvtx-cu12; do
  href=$(pick "$INDEX" "$pkg" "cp310|py3-none-any|py3-none-manylinux")
  if [ -z "$href" ]; then
    echo "!! no wheel for $pkg on aliyun cu128"
  else
    echo "$(absurl "$INDEX" "$pkg" "$href")" >> /mnt/data/wheels/list.txt
    echo "  + $pkg -> $href"
  fi
done

# --- pure-python deps from Tsinghua PyPI (PEP 503) ---
for pkg in filelock typing-extensions sympy networkx jinja2 fsspec; do
  href=$(pick "$TUNA" "$pkg" "cp310|py3-none-any")
  if [ -z "$href" ]; then
    echo "!! no wheel for $pkg on tuna"
  else
    echo "$(absurl "$TUNA" "$pkg" "$href")" >> /mnt/data/wheels/list.txt
    echo "  + $pkg -> $href"
  fi
done

echo "=== downloading $(wc -l < /mnt/data/wheels/list.txt) wheels in parallel ==="
cat /mnt/data/wheels/list.txt | xargs -P 3 -I{} bash -c '
  url="$1"
  fn=$(basename "$url" | sed "s/%2B/+/g")
  echo "[$(date +%H:%M:%S)] start $fn"
  curl -sS -C - --retry 20 --retry-all-errors --retry-delay 2 -m 3600 -o "/mnt/data/wheels/$fn" "$url"
  rc=$?
  if [ $rc -ne 0 ]; then echo "[$(date +%H:%M:%S)] FAIL $fn rc=$rc"; fi
  echo "[$(date +%H:%M:%S)] done  $fn rc=$rc"
' _ {}

echo "=== torch pinned deps (from downloaded wheel) ==="
cd "$WHEELS"
unzip -o -q torch-2.7.1+cu128-cp310-cp310-manylinux_2_28_x86_64.whl \
  '*/METADATA' -d /tmp/torchmeta 2>/dev/null
grep -E '^(Requires-Dist|Requires-Python):' /tmp/torchmeta/*/METADATA 2>/dev/null | head -30

echo "=== offline install ==="
/mnt/data/envs/ds/bin/pip install --no-index --find-links "$WHEELS" \
  "torch==2.7.1+cu128" 2>&1 | tail -20
echo "=== step13 done rc=$? ==="
