"""Consolidate verl FSDP DTensor shards into a single HF pytorch_model.bin.

Usage: python step112_consolidate_fsdp.py <actor_dir> <out_dir>
The actor dir contains model_world_size_<ws>_rank_<i>.pt and huggingface/ (config+tokenizer).
"""
import os, sys, shutil
import torch
from torch.distributed.tensor import Shard

actor_dir = sys.argv[1]
out_dir = sys.argv[2]
files = sorted(f for f in os.listdir(actor_dir) if f.startswith("model_world_size_") and f.endswith(".pt"))
assert files, f"no shard files in {actor_dir}"

shards = [torch.load(os.path.join(actor_dir, f), map_location="cpu", weights_only=False) for f in files]
print("loaded", len(shards), "shards:", files)

full = {}
shard_dim_counts = {}
cat_dim_examples = {}
for k in shards[0]:
    vals = []
    placements = None
    for sd in shards:
        v = sd[k]
        if hasattr(v, "to_local"):
            if placements is None:
                placements = v.placements
            v = v.to_local()
        vals.append(v)
    s0 = vals[0]
    sharded = placements is not None and any(isinstance(p, Shard) for p in placements)
    if sharded:
        dim = 0
        for p in placements:
            if isinstance(p, Shard):
                dim = p.dim
        cat = torch.cat(vals, dim=dim)
        full[k] = cat
        tag = f"cat{dim}"
        cat_dim_examples.setdefault(tag, []).append((k, tuple(cat.shape)))
    else:
        full[k] = s0.clone()
        tag = "repl"
    shard_dim_counts[tag] = shard_dim_counts.get(tag, 0) + 1

print("key summary:", shard_dim_counts, "total", len(full))
for tag, ex in cat_dim_examples.items():
    print("cat", tag, "examples:", ex[:4])

# sanity: shapes should match the original model's config
os.makedirs(out_dir, exist_ok=True)
hf_src = os.path.join(actor_dir, "huggingface")
if os.path.isdir(hf_src):
    for fn in os.listdir(hf_src):
        shutil.copy2(os.path.join(hf_src, fn), os.path.join(out_dir, fn))
torch.save(full, os.path.join(out_dir, "pytorch_model.bin"))
print("saved ->", out_dir)
