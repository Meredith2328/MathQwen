#!/bin/bash
grep -oE "rewards/reward_fn/mean.: .[0-9.]+" /mnt/data/logs_agent_train.log | tail -10
echo "--- early ---"
grep -oE "rewards/reward_fn/mean.: .[0-9.]+" /mnt/data/logs_agent_train.log | head -5
