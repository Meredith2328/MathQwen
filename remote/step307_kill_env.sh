#!/bin/bash
pkill -f 'step301_setup_ds_env' 2>/dev/null
pkill -f 'pip install' 2>/dev/null
sleep 2
ps aux | grep -E 'step301|pip install' | grep -v grep | wc -l
echo killed
