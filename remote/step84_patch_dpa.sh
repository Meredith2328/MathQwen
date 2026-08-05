#!/bin/bash
set -e
FILE=/mnt/data/projects/Megatron-LM/megatron/core/transformer/dot_product_attention.py
/mnt/data/miniconda3/bin/python - "$FILE" <<'PY'
import sys
p = sys.argv[1]
s = open(p).read()
old = """        assert packed_seq_params is None, (
            "Packed sequence is not supported by DotProductAttention."
            "Please use TEDotProductAttention instead."
        )
        assert attention_bias is None, "Attention bias is not supported for DotProductAttention."
"""
new = """        if packed_seq_params is not None:
            # patched: support THD packed sequences via flash-attn varlen (sm_120 local impl)
            from flash_attn import flash_attn_varlen_func
            assert attention_bias is None, "Attention bias is not supported for DotProductAttention."
            out = flash_attn_varlen_func(
                query,
                key,
                value,
                cu_seqlens_q=packed_seq_params.cu_seqlens_q,
                cu_seqlens_k=packed_seq_params.cu_seqlens_kv,
                max_seqlen_q=packed_seq_params.max_seqlen_q,
                max_seqlen_k=packed_seq_params.max_seqlen_kv,
                softmax_scale=self.softmax_scale,
                causal=(self.attn_mask_type == AttnMaskType.causal),
                dropout_p=0.0,
            )
            t, h, d = out.shape
            return out.reshape(t, h * d)
        assert attention_bias is None, "Attention bias is not supported for DotProductAttention."
"""
assert old in s, "pattern not found"
open(p, "w").write(s.replace(old, new))
print("patched DotProductAttention packed path")
PY
bash /mnt/data/scripts/step68_megatron_smoke.sh
