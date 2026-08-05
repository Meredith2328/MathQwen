#!/bin/bash
echo "=== cache files touched in last 2 min ==="
find ~/.cache/pip/http -type f -newermt '-2 minutes' 2>/dev/null | head -5
echo "=== newest cache files ==="
find ~/.cache/pip/http -type f -printf '%T@ %s %p\n' 2>/dev/null | sort -rn | head -5
echo "=== pip established conns ==="
ss -tnp 2>/dev/null | grep -E 'ESTAB' | head -8
echo "=== ds pip procs ==="
ps -ef | grep 'envs/ds/bin' | grep -v grep
