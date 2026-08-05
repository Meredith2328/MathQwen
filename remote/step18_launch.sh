#!/bin/bash
rm -f /mnt/data/wheels/torch271cu128-cp310-ds.whl
setsid nohup bash /mnt/data/scripts/step18_model_resume.sh > /mnt/data/logs/model_dl.log 2>&1 < /dev/null &
sleep 5
tail -3 /mnt/data/logs/model_dl.log
