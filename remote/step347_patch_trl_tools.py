"""Patch TRL 1.9.2 grpo_trainer._tool_call_loop to accept plain-string completions (Qwen3 non-VLM)."""
import re
import shutil

P = "/mnt/data/envs/ds/lib/python3.10/site-packages/trl/trainer/grpo_trainer.py"
shutil.copy(P, P + ".bak2")
src = open(P).read()

old = """    def _tool_call_loop(self, prompts, prompt_ids, completion_ids, completions, logprobs, images, multimodal_fields):
        # Tool execution loop: execute tools, then regenerate completions with tool results appended to the prompt
        tool_calls = [completion[0].get("tool_calls") for completion in completions]"""

new = """    def _tool_call_loop(self, prompts, prompt_ids, completion_ids, completions, logprobs, images, multimodal_fields):
        # PATCH: plain-text tokenizers yield string completions; convert to message dicts for tool parsing.
        if completions and isinstance(completions[0], str):
            _converted = []
            for _c in completions:
                _calls = []
                for _m in re.finditer(r'<tool_call>\\s*(\\{.*?\\})\\s*</tool_call>', _c, re.DOTALL):
                    try:
                        _d = json.loads(_m.group(1))
                        _calls.append({"type": "function", "function": {"name": _d.get("name"),
                                                                         "arguments": _d.get("arguments", {})}})
                    except Exception:
                        pass
                _msg = {"role": "assistant", "content": _c}
                if _calls:
                    _msg["tool_calls"] = _calls
                _converted.append([_msg])
            completions = _converted
        # Tool execution loop: execute tools, then regenerate completions with tool results appended to the prompt
        tool_calls = [completion[0].get("tool_calls") for completion in completions]"""

assert old in src, "pattern not found"
src = src.replace(old, new)
open(P, "w").write(src)
print("patched _tool_call_loop")
