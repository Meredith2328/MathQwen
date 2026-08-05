#!/usr/bin/env python3
"""Chunked resumable downloader (stdlib only).

Usage: python download_chunked.py <url> <out_path> [num_parts] [workers]
"""

import os
import sys
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from urllib.request import Request, urlopen

UA = "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0 Safari/537.36"


def get_size(url):
    req = Request(url, headers={"User-Agent": UA, "Range": "bytes=0-0"})
    with urlopen(req, timeout=30) as r:
        cr = r.headers.get("Content-Range", "")
        total = int(cr.split("/")[-1])
        return total


def fetch_part(url, start, end, path):
    if os.path.exists(path) and os.path.getsize(path) == (end - start + 1):
        return
    tmp = path + ".tmp"
    for attempt in range(20):
        try:
            done = os.path.getsize(tmp) if os.path.exists(tmp) else 0
            if start + done > end:
                done = 0
            req = Request(url, headers={"User-Agent": UA, "Range": f"bytes={start + done}-{end}"})
            mode = "ab" if done else "wb"
            with urlopen(req, timeout=180) as resp, open(tmp, mode) as f:
                while True:
                    chunk = resp.read(1 << 20)
                    if not chunk:
                        break
                    f.write(chunk)
            if os.path.getsize(tmp) == (end - start + 1):
                os.replace(tmp, path)
                return
            raise RuntimeError("short read")
        except Exception as e:
            print(f"part {start} attempt {attempt} failed: {e}", flush=True)
            import time
            time.sleep(3)
    raise RuntimeError(f"part {start} failed after retries")


def main():
    url, out = sys.argv[1], sys.argv[2]
    parts = int(sys.argv[3]) if len(sys.argv) > 3 else 32
    workers = int(sys.argv[4]) if len(sys.argv) > 4 else 8
    total = get_size(url)
    print(f"total size: {total}", flush=True)
    size = max(1, total // parts)
    ranges = []
    for i in range(parts):
        s = i * size
        e = (total - 1) if i == parts - 1 else (min((i + 1) * size - 1, total - 1))
        ranges.append((s, e))
    part_dir = out + ".parts"
    os.makedirs(part_dir, exist_ok=True)

    lock = threading.Lock()
    done_count = [0]

    def work(r):
        s, e = r
        path = os.path.join(part_dir, f"{s:012d}")
        fetch_part(url, s, e, path)
        with lock:
            done_count[0] += 1
            if done_count[0] % 4 == 0 or done_count[0] == parts:
                print(f"parts done: {done_count[0]}/{parts}", flush=True)

    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(work, r) for r in ranges]
        for f in as_completed(futs):
            f.result()

    with open(out, "wb") as fout:
        for s, e in ranges:
            path = os.path.join(part_dir, f"{s:012d}")
            with open(path, "rb") as f:
                while True:
                    b = f.read(1 << 20)
                    if not b:
                        break
                    fout.write(b)
    got = os.path.getsize(out)
    print(f"DONE {out} size={got} expected={total} ok={got == total}", flush=True)


if __name__ == "__main__":
    main()
