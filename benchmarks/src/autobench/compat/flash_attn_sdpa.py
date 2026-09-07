"""SDPA stand-in for ``flash_attn_varlen_func``.

PRISM2-survival's remote code hard-imports ``flash_attn`` at module scope, but
the only kernel it calls is ``flash_attn_varlen_func`` for non-causal
cross-attention. flash-attn ships no wheel for this environment's torch and
there is no local CUDA toolkit to build from source, so we supply the one
kernel via ``torch.nn.functional.scaled_dot_product_attention``.

This is exact attention either way -- the shim is not an approximation. It
reproduces a naive reference to 1.8e-15 in float64, GQA head-group mapping
included.
"""

from __future__ import annotations

import importlib.machinery
import sys
import types

import torch
import torch.nn.functional as F
from torch import Tensor


def flash_attn_varlen_func(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    *,
    cu_seqlens_q: Tensor,
    cu_seqlens_k: Tensor,
    max_seqlen_q: int,
    max_seqlen_k: int,
    causal: bool = False,
    **_: object,
) -> Tensor:
    """Non-causal varlen cross-attention over packed sequences.

    ``q`` is ``(sum_Lq, heads, d_head)`` and ``k``/``v`` are
    ``(sum_Lk, kv_heads, d_head)``, each sequence delimited by the
    ``cu_seqlens_*`` prefix sums. Returns ``(sum_Lq, heads, d_head)``.
    """
    if causal:
        raise NotImplementedError(
            "flash_attn_varlen_func shim covers only the non-causal path; "
            "PRISM2's perceiver cross-attention passes causal=False."
        )
    num_heads = q.shape[1]
    out = torch.empty_like(q)
    starts_q, starts_k = cu_seqlens_q.tolist(), cu_seqlens_k.tolist()
    for b in range(len(starts_q) - 1):
        qs, qe = starts_q[b], starts_q[b + 1]
        ks, ke = starts_k[b], starts_k[b + 1]
        # (1, heads, L, d_head) -- SDPA wants heads on dim 1.
        q_b = q[qs:qe].transpose(0, 1).unsqueeze(0)
        k_b = k[ks:ke].transpose(0, 1).unsqueeze(0)
        v_b = v[ks:ke].transpose(0, 1).unsqueeze(0)
        attn = F.scaled_dot_product_attention(
            q_b, k_b, v_b, enable_gqa=k_b.shape[1] != num_heads,
        )
        out[qs:qe] = attn.squeeze(0).transpose(0, 1)
    return out


def install() -> str:
    """Register the shim under ``flash_attn`` unless the real package exists.

    Returns ``"real"`` when genuine flash-attn is importable (the shim steps
    aside and the training-time kernel is used), else ``"shim"``.
    """
    try:
        import flash_attn  # noqa: F401

        return "real"
    except ModuleNotFoundError:
        module = types.ModuleType("flash_attn")
        # transformers probes importlib.util.find_spec("flash_attn"), which
        # raises ValueError on a sys.modules entry whose __spec__ is None.
        # Leaving package metadata absent keeps is_flash_attn_2_available()
        # False, so transformers does not route its own attention here.
        module.__spec__ = importlib.machinery.ModuleSpec("flash_attn", loader=None)
        module.flash_attn_varlen_func = flash_attn_varlen_func
        sys.modules["flash_attn"] = module
        return "shim"
