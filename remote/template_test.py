import math

from transformers import AutoTokenizer


def calculator(expression: str) -> str:
    """Evaluate a basic arithmetic expression.

    Args:
        expression: The arithmetic expression to evaluate, e.g. "123*456".
    """
    return str(eval(expression, {"__builtins__": {}}, math.__dict__))


tok = AutoTokenizer.from_pretrained("/mnt/data/models/Qwen3-0.6B", trust_remote_code=True)

query = "Compute 123456 * 7890 first, then add 111111 to the result, then multiply by 2222. Use the calculator tool for each step and report the final answer."
messages = [
    {"role": "user", "content": query},
    {"role": "assistant", "content": '<tool_call>\n{"name": "calculator", "arguments": {"expression": "123456 * 7890"}}\n</tool_call>'},
    {"role": "user", "content": "<tool_response>974067840</tool_response>"},
    {"role": "assistant", "content": '<tool_call>\n{"name": "calculator", "arguments": {"expression": "974067840 + 111111"}}\n</tool_call>'},
    {"role": "user", "content": "<tool_response>974178951</tool_response>"},
    {"role": "assistant", "content": "The final result is 2164625668722."},
]

full = tok.apply_chat_template(messages, tools=[calculator], tokenize=False)
prompt = tok.apply_chat_template(messages[:1], tools=[calculator], tokenize=False, add_generation_prompt=True)
print("FULL len:", len(full))
print("PROMPT len:", len(prompt))
print("full starts with prompt:", full.startswith(prompt))
print("---PROMPT---")
print(prompt)
print("---COMPLETION---")
print(full[len(prompt):])
