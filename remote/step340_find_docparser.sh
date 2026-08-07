#!/bin/bash
grep -rln 'DocstringParsingException' /mnt/data/envs/ds/lib/python3.10/site-packages/transformers/ | head -3
grep -rn 'Cannot generate JSON schema' /mnt/data/envs/ds/lib/python3.10/site-packages/transformers/ | head -3
