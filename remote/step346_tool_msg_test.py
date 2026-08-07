from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained("/mnt/data/models/Qwen3-0.6B", trust_remote_code=True)

msgs = [
    {"role": "user", "content": "Compute 123*456."},
    {"role": "assistant", "content": "Let me compute.",
     "tool_calls": [{"type": "function", "function": {"name": "calculator", "arguments": {"expression": "123*456"}}}]},
    {"role": "tool", "name": "calculator", "content": "56088"},
]
try:
    s = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    print("RENDER OK:")
    print(s[:500])
except Exception as e:
    print("RENDER ERR:", repr(e)[:300])
