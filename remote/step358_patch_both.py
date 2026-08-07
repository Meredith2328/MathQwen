"""Extend the tool-call conversion patch to also handle message-dict completions (conversational prompts)."""
import re

P = "/mnt/data/envs/ds/lib/python3.10/site-packages/trl/trainer/grpo_trainer.py"
src = open(P).read()

old = """        if completions and isinstance(completions[0], str):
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
            if os.environ.get("TRL_TOOL_DEBUG"):
                print("TRL_TOOL_DEBUG first completion:", repr(completions[0][:300]), flush=True)
            completions = _converted"""

new = """        def _parse_tool_calls(_text):
            _calls = []
            for _m in re.finditer(r'<tool_call>\\s*(\\{.*?\\})\\s*</tool_call>', _text, re.DOTALL):
                try:
                    _d = json.loads(_m.group(1))
                    _calls.append({"type": "function", "function": {"name": _d.get("name"),
                                                                     "arguments": _d.get("arguments", {})}})
                except Exception:
                    pass
            return _calls
        if completions and isinstance(completions[0], str):
            _converted = []
            for _c in completions:
                _msg = {"role": "assistant", "content": _c}
                _calls = _parse_tool_calls(_c)
                if _calls:
                    _msg["tool_calls"] = _calls
                _converted.append([_msg])
            if os.environ.get("TRL_TOOL_DEBUG"):
                print("TRL_TOOL_DEBUG first completion:", repr(completions[0][:300]), flush=True)
            completions = _converted
        elif completions and isinstance(completions[0], list) and completions[0] and isinstance(completions[0][0], dict):
            for _comp in completions:
                _msg = _comp[0]
                if "tool_calls" not in _msg and isinstance(_msg.get("content"), str):
                    _calls = _parse_tool_calls(_msg["content"])
                    if _calls:
                        _msg["tool_calls"] = _calls"""

assert old in src, "pattern not found"
src = src.replace(old, new)
open(P, "w").write(src)
print("both-case patch applied")
