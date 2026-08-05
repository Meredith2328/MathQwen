import torch, os
ckpt = "/mnt/data/projects/chap11/verl/ckpt/qwen3_0_6b_grpo_canonical/global_step_45/actor"
sd0 = torch.load(os.path.join(ckpt, "model_world_size_2_rank_0.pt"), map_location="cpu", weights_only=False)
sd1 = torch.load(os.path.join(ckpt, "model_world_size_2_rank_1.pt"), map_location="cpu", weights_only=False)
keys = ["model.embed_tokens.weight", "model.layers.0.self_attn.q_proj.weight", "model.layers.0.input_layernorm.weight", "model.norm.weight"]
for k in keys:
    for name, sd in [("r0", sd0), ("r1", sd1)]:
        v = sd[k]
        print(k, name, "type:", type(v).__name__, "shape:", tuple(v.shape))
        if hasattr(v, "placements"):
            print("   placements:", v.placements, "mesh:", getattr(v, "mesh", None))
        if hasattr(v, "to_local"):
            loc = v.to_local()
            print("   to_local shape:", tuple(loc.shape))
    print("---")
