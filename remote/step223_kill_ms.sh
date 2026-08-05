#!/bin/bash
pkill -f 'pip install' 2>/dev/null
pkill -f 'modelscope' 2>/dev/null
sleep 1
ps aux | grep -E 'pip install|modelscope' | grep -v grep | head -3
echo killed
