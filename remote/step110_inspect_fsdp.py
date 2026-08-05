import torch, json, os
ckpt = "/mnt/data/projects/chap11/verl/ckpt/qwen3_0_6b_grpo_canonical/global_step_45/actor"
print("fsdp_config:", open(os.path.join(ckpt, "fsdp_config.json")).read()[:500])
sd0 = torch.load(os.path.join(ckpt, "model_world_size_2_rank_0.pt"), map_location="cpu", weights_only=False)
print("type:", type(sd0))
if isinstance(sd0, dict):
    print("keys:", list(sd0.keys())[:20])
    for k in list(sd0.keys())[:12]:
        v = sd0[k]
        if hasattr(v, "shape"):
            print(k, tuple(v.shape), v.dtype)
        else:
            print(k, type(v), str(v)[:100])
    # check if values are wrapped
    for k in list(sd0.keys())[:5]:
        v = sd0[k]
        print("----", k, "attrs:", getattr(v, "attrs", None), "fsdp_path:", getattr(v, "_fsdp_path", None))
