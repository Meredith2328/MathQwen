#!/bin/bash
tail -c 3000 /mnt/data/projects/chap11/verl/logs/verl_n4.log | tr '\r' '\n' | tail -25
