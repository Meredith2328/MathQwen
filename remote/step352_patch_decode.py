"""Keep special tokens in decoded completions when tools are used (so <tool_call> markers survive)."""
P = "/mnt/data/envs/ds/lib/python3.10/site-packages/trl/trainer/grpo_trainer.py"
src = open(P).read()
old = "completions = self.processing_class.batch_decode(completion_ids, skip_special_tokens=True)"
assert old in src, "pattern not found"
src = src.replace(old, "completions = self.processing_class.batch_decode(completion_ids, skip_special_tokens=not self.tools)", 1)
open(P, "w").write(src)
print("decode patch applied")
