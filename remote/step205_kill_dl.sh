#!/bin/bash
pkill -f 'step203_dl_70b' 2>/dev/null
pkill -f 'aria2c' 2>/dev/null
sleep 2
ps aux | grep -E 'step203|aria2c' | grep -v grep | head -3
echo "killed"
