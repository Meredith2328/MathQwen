"""Patch TRL 1.9.2 sft_trainer to handle functools.partial model.forward (bnb/device_map)."""
import shutil
import os

P = "/mnt/data/envs/ds/lib/python3.10/site-packages/trl/trainer/sft_trainer.py"
shutil.copy(P, P + ".bak")
src = open(P).read()
old = "_chunked_ce_forward.__signature__ = inspect.signature(original_forward.__func__)"
new = (
    "_sig_src = getattr(original_forward, '__func__', original_forward)\n"
    "    _chunked_ce_forward.__signature__ = inspect.signature(_sig_src)"
)
assert old in src, "pattern not found"
src = src.replace(old, new)
open(P, "w").write(src)
print("patched trl sft_trainer.py")
