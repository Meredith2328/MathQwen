#!/bin/bash
ps -ef | grep -E 'step13_fetch|xargs -P|curl -sS' | grep -v grep | awk '{print $2}' | xargs -r kill -9
sleep 1
ps -ef | grep -E 'step13_fetch|xargs -P|curl -sS' | grep -v grep | wc -l
