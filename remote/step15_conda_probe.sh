#!/bin/bash
export PATH=/mnt/data/miniconda3/bin:$PATH
echo '=== TUNA anaconda cloud pytorch repodata speed test ==='
t0=$(date +%s)
curl -s --max-time 30 -r 0-20971519 -o /tmp/repodata_test.json https://mirrors.tuna.tsinghua.edu.cn/anaconda/cloud/pytorch/linux-64/repodata.json
t1=$(date +%s)
echo "20MB in $((t1-t0))s -> $(( 20971520 / 1024 / (t1-t0) )) KB/s"
rm -f /tmp/repodata_test.json
echo '=== conda search pytorch 2.7.1 (cuda12.8) ==='
timeout 120 conda search -c https://mirrors.tuna.tsinghua.edu.cn/anaconda/cloud/pytorch -c https://mirrors.tuna.tsinghua.edu.cn/anaconda/cloud/conda-forge "pytorch=2.7.1=*cuda12.8*" 2>&1 | tail -8
echo '=== conda search pytorch 2.9.0 (cuda12.8/12.9) ==='
timeout 120 conda search -c https://mirrors.tuna.tsinghua.edu.cn/anaconda/cloud/pytorch -c https://mirrors.tuna.tsinghua.edu.cn/anaconda/cloud/conda-forge "pytorch=2.9.0=*cuda12*" 2>&1 | tail -8
