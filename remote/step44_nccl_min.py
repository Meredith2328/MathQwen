import os
import sys
import torch
import torch.distributed as dist


def main():
    dist.init_process_group("nccl")
    rank = dist.get_rank()
    torch.cuda.set_device(rank % torch.cuda.device_count())
    mode = os.environ.get("TEST_MODE", "fp32")
    t = torch.ones(1024, device="cuda") * rank
    dist.all_reduce(t)
    print(f"rank{rank}: fp32 all_reduce ok", flush=True)
    if mode == "bf16":
        t2 = torch.randn(4096, 4096, device="cuda", dtype=torch.bfloat16)
        dist.all_reduce(t2)
        print(f"rank{rank}: bf16 big all_reduce ok", flush=True)
    if mode == "fp16":
        t2 = torch.randn(4096, 4096, device="cuda", dtype=torch.float16)
        dist.all_reduce(t2)
        print(f"rank{rank}: fp16 big all_reduce ok", flush=True)
    dist.barrier()
    print(f"rank{rank}: barrier ok", flush=True)
    dist.destroy_process_group()
    print(f"rank{rank}: done", flush=True)


if __name__ == "__main__":
    main()
