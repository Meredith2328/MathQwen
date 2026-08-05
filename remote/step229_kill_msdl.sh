#!/bin/bash
pkill -f 'modelscope download' 2>/dev/null
pkill -f 'modelscope' 2>/dev/null
sleep 1
ps aux | grep -E 'modelscope' | grep -v grep | head -3
echo killed-ms-dl
