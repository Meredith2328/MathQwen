#!/bin/bash
echo "=== install jmespath ==="
/mnt/data/envs/ds/bin/python -m pip install -q -i https://mirrors.aliyun.com/pypi/simple/ jmespath 2>&1 | tail -2
/mnt/data/envs/ds/bin/python -c 'import jmespath; print("jmespath ok")' 2>&1 | tail -1
echo "=== test Qwen3 tool chat template ==="
/mnt/data/envs/ds/bin/python - <<'PY'
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained("/mnt/data/models/Qwen3-0.6B", trust_remote_code=True)
def calculator(expression: str) -> str:
    """Evaluate a basic arithmetic expression.

    Args:
        expression: The arithmetic expression to evaluate, e.g. "123*456".

    Returns:
        str: The numeric result.
    """
    return str(eval(expression))
try:
    s = tok.apply_chat_template(
        [{"role": "user", "content": "What is 123*456?"}],
        tools=[calculator], add_generation_prompt=True, tokenize=False)
    print("TOOL RENDER OK:")
    print(s[:300])
except Exception as e:
    print("TOOL RENDER ERR:", repr(e)[:200])
PY
