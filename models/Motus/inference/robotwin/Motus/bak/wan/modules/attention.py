# Copyright 2024-2025 The Alibaba Wan Team Authors. All rights reserved.
import math
import os
import torch

try:
    import flash_attn_interface
    FLASH_ATTN_3_AVAILABLE = True
except ModuleNotFoundError:
    FLASH_ATTN_3_AVAILABLE = False

try:
    import flash_attn
    FLASH_ATTN_2_AVAILABLE = True
except ModuleNotFoundError:
    FLASH_ATTN_2_AVAILABLE = False

import warnings

__all__ = [
    'flash_attention',
    'attention',
]


def _eager_attention_with_hook(q, k, v, q_lens, k_lens, softmax_scale, causal, dropout_p, dtype, *, module=None):
    """
    Eager (non-fused) attention replacement for flash_attention, used only when the
    MOTUS_FUSION_MASK env var is set and the caller passes `module` (the trimodal joint
    self-attention): it materialises the pre-softmax scores so the expert-connectivity
    mask installed by train/fusion_mask.py can be applied before the softmax. Returns
    the same shape as flash_attention: [B, Lq, Nq, C2].

    NOTE: This is ~5-10x slower than flash_attn (no kernel fusion, materialises the
    [B, Nq, Lq, Lk] attention matrix). Only enabled when the env var is set so the
    normal (dense) path is unaffected. Numerics: QK^T is formed in the input dtype
    (bf16) and only the softmax runs in fp32, so this path is not bit-identical to
    flash attention; the sparse arms are trained and evaluated through this same path.
    """
    # Input shapes:  q [B, Lq, Nq, C1], k [B, Lk, Nk, C1], v [B, Lk, Nk, C2]
    half_dtypes = (torch.float16, torch.bfloat16)
    out_dtype = q.dtype
    if q.dtype not in half_dtypes:
        q = q.to(dtype)
    if k.dtype not in half_dtypes:
        k = k.to(dtype)
    if v.dtype not in half_dtypes:
        v = v.to(dtype)

    B, Lq, Nq, C1 = q.shape
    _, Lk, Nk, C2 = v.shape

    # GQA support: if Nq > Nk, repeat k/v along head dim to match q
    if Nq != Nk:
        assert Nq % Nk == 0, f"Nq ({Nq}) must be divisible by Nk ({Nk}) for GQA"
        rep = Nq // Nk
        k = k.repeat_interleave(rep, dim=2)
        v = v.repeat_interleave(rep, dim=2)
        Nk = Nq

    # Move to [B, N, L, C] for matmul
    qb = q.transpose(1, 2)  # [B, Nq, Lq, C1]
    kb = k.transpose(1, 2)  # [B, Nk, Lk, C1]
    vb = v.transpose(1, 2)  # [B, Nk, Lk, C2]

    # scale
    if softmax_scale is None:
        softmax_scale = 1.0 / math.sqrt(C1)

    # raw scores [B, Nq, Lq, Lk]
    scores = torch.matmul(qb, kb.transpose(-2, -1)) * softmax_scale

    # padding mask via k_lens (mask out keys beyond k_lens[b] per batch entry)
    if k_lens is not None:
        # k_lens: [B] int; mask shape [B, 1, 1, Lk]
        rng = torch.arange(Lk, device=scores.device)
        key_mask = rng[None, :] >= k_lens.to(scores.device)[:, None]  # [B, Lk] True = pad
        scores = scores.masked_fill(key_mask[:, None, None, :], float('-inf'))

    # causal mask
    if causal:
        cm = torch.ones(Lq, Lk, device=scores.device, dtype=torch.bool).triu(1)
        scores = scores.masked_fill(cm[None, None, :, :], float('-inf'))

    # Expert-connectivity mask (pre-softmax, after padding/causal masks).
    # Convention identical to those masks: True = removed, masked_fill(-inf).
    # Only fires when the trimodal WanSelfAttention.forward call passes module=self
    # AND `_attn_score_modifier` was installed by train/fusion_mask.py.
    if module is not None:
        modifier = getattr(module, "_attn_score_modifier", None)
        if modifier is not None:
            scores = modifier(scores, module)

    # softmax in fp32 for numerical stability, then back to bf16/fp16
    weights = torch.softmax(scores.float(), dim=-1).to(qb.dtype)
    if dropout_p > 0.0:
        weights = torch.nn.functional.dropout(weights, p=dropout_p, training=False)

    # output: weights @ v -> [B, Nq, Lq, C2]
    out = torch.matmul(weights, vb)
    # back to [B, Lq, Nq, C2]
    out = out.transpose(1, 2).contiguous()
    return out.to(out_dtype)


def flash_attention(
    q,
    k,
    v,
    q_lens=None,
    k_lens=None,
    dropout_p=0.,
    softmax_scale=None,
    q_scale=None,
    causal=False,
    window_size=(-1, -1),
    deterministic=False,
    dtype=torch.bfloat16,
    version=None,
    module=None,
):
    """
    q:              [B, Lq, Nq, C1].
    k:              [B, Lk, Nk, C1].
    v:              [B, Lk, Nk, C2]. Nq must be divisible by Nk.
    q_lens:         [B].
    k_lens:         [B].
    dropout_p:      float. Dropout probability.
    softmax_scale:  float. The scaling of QK^T before applying softmax.
    causal:         bool. Whether to apply causal attention mask.
    window_size:    (left right). If not (-1, -1), apply sliding window local attention.
    deterministic:  bool. If True, slightly slower and uses more memory.
    dtype:          torch.dtype. Apply when dtype of q/k/v is not float16/bfloat16.
    """
    # When MOTUS_FUSION_MASK is set we need the eager path (to mask scores pre-softmax),
    # but ONLY for the trimodal joint self-attn call, which passes module=self.
    # Cross-attn and the standard video-only self-attn do not pass module: they carry
    # no mask, and keeping them on the fused flash kernel is critical for memory (eager
    # materialises the full [B,H,L,L] attention matrix at every attention).
    if os.environ.get("MOTUS_FUSION_MASK") and module is not None:
        return _eager_attention_with_hook(
            q, k, v, q_lens, k_lens, softmax_scale, causal, dropout_p, dtype,
            module=module,
        )

    half_dtypes = (torch.float16, torch.bfloat16)
    assert dtype in half_dtypes
    assert q.device.type == 'cuda' and q.size(-1) <= 256

    # params
    b, lq, lk, out_dtype = q.size(0), q.size(1), k.size(1), q.dtype

    def half(x):
        return x if x.dtype in half_dtypes else x.to(dtype)

    # preprocess query
    if q_lens is None:
        q = half(q.flatten(0, 1))
        q_lens = torch.tensor(
            [lq] * b, dtype=torch.int32).to(
                device=q.device, non_blocking=True)
    else:
        q = half(torch.cat([u[:v] for u, v in zip(q, q_lens)]))

    # preprocess key, value
    if k_lens is None:
        k = half(k.flatten(0, 1))
        v = half(v.flatten(0, 1))
        k_lens = torch.tensor(
            [lk] * b, dtype=torch.int32).to(
                device=k.device, non_blocking=True)
    else:
        k = half(torch.cat([u[:v] for u, v in zip(k, k_lens)]))
        v = half(torch.cat([u[:v] for u, v in zip(v, k_lens)]))

    q = q.to(v.dtype)
    k = k.to(v.dtype)

    if q_scale is not None:
        q = q * q_scale

    if version is not None and version == 3 and not FLASH_ATTN_3_AVAILABLE:
        warnings.warn(
            'Flash attention 3 is not available, use flash attention 2 instead.'
        )

    # apply attention
    if (version is None or version == 3) and FLASH_ATTN_3_AVAILABLE:
        # Note: dropout_p, window_size are not supported in FA3 now.
        x = flash_attn_interface.flash_attn_varlen_func(
            q=q,
            k=k,
            v=v,
            cu_seqlens_q=torch.cat([q_lens.new_zeros([1]), q_lens]).cumsum(
                0, dtype=torch.int32).to(q.device, non_blocking=True),
            cu_seqlens_k=torch.cat([k_lens.new_zeros([1]), k_lens]).cumsum(
                0, dtype=torch.int32).to(q.device, non_blocking=True),
            seqused_q=None,
            seqused_k=None,
            max_seqlen_q=lq,
            max_seqlen_k=lk,
            softmax_scale=softmax_scale,
            causal=causal,
            deterministic=deterministic)[0].unflatten(0, (b, lq))
    else:
        assert FLASH_ATTN_2_AVAILABLE
        x = flash_attn.flash_attn_varlen_func(
            q=q,
            k=k,
            v=v,
            cu_seqlens_q=torch.cat([q_lens.new_zeros([1]), q_lens]).cumsum(
                0, dtype=torch.int32).to(q.device, non_blocking=True),
            cu_seqlens_k=torch.cat([k_lens.new_zeros([1]), k_lens]).cumsum(
                0, dtype=torch.int32).to(q.device, non_blocking=True),
            max_seqlen_q=lq,
            max_seqlen_k=lk,
            dropout_p=dropout_p,
            softmax_scale=softmax_scale,
            causal=causal,
            window_size=window_size,
            deterministic=deterministic).unflatten(0, (b, lq))

    # output
    return x.type(out_dtype)


def attention(
    q,
    k,
    v,
    q_lens=None,
    k_lens=None,
    dropout_p=0.,
    softmax_scale=None,
    q_scale=None,
    causal=False,
    window_size=(-1, -1),
    deterministic=False,
    dtype=torch.bfloat16,
    fa_version=None,
):
    if FLASH_ATTN_2_AVAILABLE or FLASH_ATTN_3_AVAILABLE:
        return flash_attention(
            q=q,
            k=k,
            v=v,
            q_lens=q_lens,
            k_lens=k_lens,
            dropout_p=dropout_p,
            softmax_scale=softmax_scale,
            q_scale=q_scale,
            causal=causal,
            window_size=window_size,
            deterministic=deterministic,
            dtype=dtype,
            version=fa_version,
        )
    else:
        if q_lens is not None or k_lens is not None:
            warnings.warn(
                'Padding mask is disabled when using scaled_dot_product_attention. It can have a significant impact on performance.'
            )
        attn_mask = None

        q = q.transpose(1, 2).to(dtype)
        k = k.transpose(1, 2).to(dtype)
        v = v.transpose(1, 2).to(dtype)

        out = torch.nn.functional.scaled_dot_product_attention(
            q, k, v, attn_mask=attn_mask, is_causal=causal, dropout_p=dropout_p)

        out = out.transpose(1, 2).contiguous()
        return out
