import torch, os
ckpt = "/mnt/data/projects/chap11/verl/ckpt/qwen3_0_6b_grpo_canonical/global_step_45/actor"
sd0 = torch.load(os.path.join(ckpt, "model_world_size_2_rank_0.pt"), map_location="cpu", weights_only=False)
sd1 = torch.load(os.path.join(ckpt, "model_world_size_2_rank_1.pt"), map_location="cpu", weights_only=False)
print("num keys:", len(sd0), len(sd1))
same = 0; diff = 0; examples = []
for k in sd0:
    a, b = sd0[k], sd1[k]
    if a.shape != b.shape:
        print("SHAPE MISMATCH", k, a.shape, b.shape); continue
    if torch.equal(a, b):
        same += 1
    else:
        diff += 1
        if len(examples) < 8:
            d = (a.float() - b.float()).abs().max().item()
            examples.append((k, tuple(a.shape), d))
print(f"identical keys: {same}, differing keys: {diff}")
for e in examples:
    print("DIFF", e)
# check a differing tensor for shard pattern
if examples:
    k = examples[0][0]
    a, b = sd0[k], sd1[k]
    print("rank0 nonzero frac:", (a != 0).float().mean().item(), "rank1:", (b != 0).float().mean().item())
    print("rank0==0 && rank1!=0 frac:", ((a == 0) & (b != 0)).float().mean().item())
    print("rank0!=0 && rank1==0 frac:", ((a != 0) & (b == 0)).float().mean().item())
