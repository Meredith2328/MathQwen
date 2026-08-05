#!/bin/bash
grep -nE -e 'attention_backend' -e 'transformer_impl' -e 'flash' /mnt/data/projects/chap11/megatron/logs/canonical.log | head -8
