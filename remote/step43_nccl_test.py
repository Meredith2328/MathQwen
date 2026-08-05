import os
import torch
import torch.distributed as dist


def main():
    dist.init_process_group("nccl")
    rank = dist.get_rank()
    ws = dist.get_world_size()
    torch.cuda.set_device(rank % torch.cuda.device_count())
    t = torch.ones(1024, device="cuda") * rank
    dist.all_reduce(t)
    print(f"rank{rank}: all_reduce ok, mean={t.mean().item()}, ws={ws}", flush=True)
    t2 = torch.randn(4096, 4096, device="cuda", dtype=torch.bfloat16)
    dist.all_reduce(t2)
    print(f"rank{rank}: big all_reduce ok", flush=True)
    dist.barrier()
    dist.destroy_process_group()
    print(f"rank{rank}: done", flush=True)


if __name__ == "__main__":
    main()
