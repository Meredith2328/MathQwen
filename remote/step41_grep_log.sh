#!/bin/bash
grep -n -E 'illegal memory|CUDA error|Traceback|File "|Exception|Assertion' /mnt/data/projects/chap11/deepspeed/logs/smoke_zero2.log | head -50
