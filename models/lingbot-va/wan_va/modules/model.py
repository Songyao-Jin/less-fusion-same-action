# Copyright 2024-2025 The Robbyant Team Authors. All rights reserved.
import logging
import math
import warnings
from copy import deepcopy

import torch
import torch.nn as nn
import torch.nn.functional as F
from diffusers.configuration_utils import ConfigMixin, register_to_config
from diffusers.models.attention import FeedForward
from diffusers.models.embeddings import (
    PixArtAlphaTextProjection,
    TimestepEmbedding,
    Timesteps,
)
from diffusers.models.modeling_utils import ModelMixin
from diffusers.models.normalization import FP32LayerNorm
from einops import rearrange
from typing import Callable, ClassVar
from torch.nn.attention.flex_attention import (
    _mask_mod_signature,
    BlockMask,
    create_block_mask,
    flex_attention,
    and_masks,
    or_masks
)
from functools import partial

try:
    from flash_attn_interface import flash_attn_func
except Exception:
    try:
        from flash_attn import flash_attn_func
    except Exception:
        # flash-attn is OPTIONAL: training uses attn_mode='flex' (torch-native flex attention)
        # and eval uses 'torch' (custom_sdpa); only attn_mode='flashattn' needs the package.
        # Without the package the flex / torch paths still work; only attn_mode='flashattn' raises.
        flash_attn_func = None

__all__ = ['WanTransformer3DModel']


def custom_sdpa(q, k, v, attn_mask=None):
    # q,k,v come in as [B, L, H, D]; SDPA wants [B, H, L, D]. attn_mask (if given) is an
    # additive float mask already in the transposed layout [B, H, L_q, L_k] (or broadcastable);
    # SDPA adds it to the QK^T scores pre-softmax inside the kernel. attn_mask=None takes the
    # unmasked path -> bit-identical to the original full-attention behavior.
    out = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2),
                                         v.transpose(1, 2), attn_mask=attn_mask)
    return out.transpose(1, 2)

class FlexAttnFunc(nn.Module):
    flex_attn: ClassVar[Callable] = torch.compile(
        flex_attention, dynamic=True, 
    )
    compiled_create_block_mask: ClassVar[Callable] = torch.compile(create_block_mask)
    attention_mask: ClassVar[BlockMask] = None
    cross_attention_mask: ClassVar[BlockMask] = None
    # layercut: back-half mask = original mask AND same-frame_id, for layers >= layer_cutoff
    attention_mask_cut: ClassVar[BlockMask] = None
    # random-cutoff control (vs layercut): per-layer self-attn BlockMask, layer_idx -> BlockMask.
    # Built in init_mask only when pruning_mode=='random'. Each layer's mask = original full mask
    # AND a (q_expert, kv_expert) keep decision from random_keep[layer]. ALL 30 layers (not just
    # back-half), unlike layercut. None/empty when pruning_mode != 'random' -> no-op.
    attention_mask_random: ClassVar[dict] = {}
    # pruning_mode is shared globally (set once by model __init__): 'none'|'random' (early-layer fusion is the separate layer_cutoff).
    # random_keep is the [num_layers, 2, 2] bool table keep[layer, q_expert, kv_expert]
    # (expert: 0=video, 1=action); same table used by train (here) and eval (WanAttention).
    pruning_mode: ClassVar[str] = 'none'
    random_keep: ClassVar[object] = None

    def __init__(
        self,
        is_cross=False,
        layer_idx=None,
        layer_cutoff=None,
    ) -> None:
        super().__init__()
        self.is_cross = is_cross
        self.layer_idx = layer_idx
        self.layer_cutoff = layer_cutoff
    
    def forward(
        self, 
        query: torch.Tensor, 
        key: torch.Tensor, 
        value: torch.Tensor,
        dtype=torch.bfloat16,
    ) -> torch.Tensor:
        q_varlen = rearrange(query[0], "s n d -> 1 n s d")
        k_varlen = rearrange(key[0], "s n d -> 1 n s d")
        v_varlen = rearrange(value[0], "s n d -> 1 n s d")

        half_dtypes = (torch.float16, torch.bfloat16)
        assert dtype in half_dtypes
        def half(x):
            return x if x.dtype in half_dtypes else x.to(dtype)
        
        q_varlen = half(q_varlen)
        k_varlen = half(k_varlen)
        v_varlen = half(v_varlen)
        q_varlen = q_varlen.to(v_varlen.dtype)
        k_varlen = k_varlen.to(v_varlen.dtype)

        # mask selection. random-cutoff (ALL self-attn layers) takes precedence over layercut.
        # layercut: back-half layers (>= layer_cutoff) use the self-only mask. Both default to the
        # original full mask when their mode is inactive -> bit-identical to original (no-op).
        use_random = (not self.is_cross) and (FlexAttnFunc.pruning_mode == 'random') \
            and (self.layer_idx is not None) and (self.layer_idx in FlexAttnFunc.attention_mask_random)
        use_cut = (not self.is_cross) and (self.layer_cutoff is not None) \
            and (self.layer_idx is not None) and (self.layer_idx >= self.layer_cutoff)
        if self.is_cross:
            block_mask = FlexAttnFunc.cross_attention_mask
        elif use_random:
            block_mask = FlexAttnFunc.attention_mask_random[self.layer_idx]
        elif use_cut:
            block_mask = FlexAttnFunc.attention_mask_cut
        else:
            block_mask = FlexAttnFunc.attention_mask

        x_out = FlexAttnFunc.flex_attn(q_varlen, k_varlen, v_varlen, block_mask=block_mask, kernel_options = {
                                                    "BLOCK_M": 64,
                                                    "BLOCK_N": 64,
                                                    "BLOCK_M1": 32,
                                                    "BLOCK_N1": 64,
                                                    "BLOCK_M2": 64,
                                                    "BLOCK_N2": 32,
                                                })

        x_out = rearrange(x_out, "b n s d -> b s n d")
        return x_out

    @staticmethod
    @torch.no_grad()
    def init_mask(
        latent_shape,
        action_shape,
        padded_length,
        chunk_size,
        window_size,
        patch_size,
        device,
        build_cut=False,
        build_random=False,
        num_layers=0,
    ):
        torch._inductor.config.realize_opcount_threshold = 100
        B, _, L_F, L_H, L_W = latent_shape
        _, _, A_F, A_H, A_W = action_shape

        latent_seq_id = torch.arange(B)[:, None, None, None].\
            expand(-1, L_F // patch_size[0], L_H // patch_size[1], L_W // patch_size[2]).flatten()
        action_seq_id = torch.arange(B)[:, None, None, None].expand(-1, A_F, A_H, A_W).flatten()
        seq_ids = torch.cat([latent_seq_id] * 2 + [action_seq_id] * 2)

        latent_frame_id = torch.arange(L_F)[None, :, None, None].expand(B, -1, L_H // patch_size[1], L_W // patch_size[2])[None].flatten()
        action_frame_id = torch.arange(A_F)[None, :, None, None].expand(B, -1, A_H, A_W)[None].flatten()
        frame_ids = torch.cat([latent_frame_id // chunk_size * 2] * 2 + [action_frame_id // chunk_size * 2 + 1] * 2)

        noise_ids = torch.cat(
            [
                torch.zeros_like(latent_frame_id),
                torch.ones_like(latent_frame_id),
                torch.zeros_like(action_frame_id),
                torch.ones_like(action_frame_id),
            ]
        )

        seq_ids = F.pad(seq_ids, (0, padded_length), value=-1)
        frame_ids = F.pad(frame_ids, (0, padded_length), value=-1)
        noise_ids = F.pad(noise_ids, (0, padded_length), value=-1)

        mask_mod = FlexAttnFunc._get_mask_mod(seq_ids.long().to(device), frame_ids.long().to(device), noise_ids.long().to(device), window_size)
        block_mask = FlexAttnFunc.compiled_create_block_mask(
                mask_mod, 1, 1, len(seq_ids), len(seq_ids), device=device, _compile=True
            )
        FlexAttnFunc.attention_mask = block_mask

        # layercut: build the back-half mask = ORIGINAL mask AND same-frame_id (additive layer-dim
        # constraint, preserves teacher-forcing noise partition). Only compiled when requested
        # (layer_cutoff is not None); otherwise no overhead.
        if build_cut:
            mask_mod_cut = FlexAttnFunc._get_cut_mask_mod(
                seq_ids.long().to(device), frame_ids.long().to(device),
                noise_ids.long().to(device), window_size)
            block_mask_cut = FlexAttnFunc.compiled_create_block_mask(
                    mask_mod_cut, 1, 1, len(seq_ids), len(seq_ids), device=device, _compile=True
                )
            FlexAttnFunc.attention_mask_cut = block_mask_cut

        # random-cutoff: build a per-layer mask for ALL num_layers layers, each = full mask AND that
        # layer's (q_expert,kv_expert) keep (random_keep[L]) OR-self. ALL layers (unlike layer_cutoff's
        # late layers only). Optimization: random_keep[L] is a 2x2 table -> at most 4 distinct patterns
        # across 30 layers, so compile once per distinct 4-bit signature and reuse -> <=4 compiles, not 30.
        if build_random and FlexAttnFunc.random_keep is not None:
            si = seq_ids.long().to(device)
            fi = frame_ids.long().to(device)
            ni = noise_ids.long().to(device)
            sig_cache = {}
            FlexAttnFunc.attention_mask_random = {}
            for L in range(num_layers):
                keep_qv = FlexAttnFunc.random_keep[L]                 # [2,2] bool
                # sig keyed only on keep_qv (4-bit): within THIS forward, window/chunk are fixed, so
                # needs_self is a deterministic function of keep_qv -> same keep_qv pattern => same mask.
                sig = int(keep_qv.reshape(-1).int().mul(torch.tensor([8, 4, 2, 1])).sum().item())
                if sig not in sig_cache:
                    needs_self = FlexAttnFunc._compute_needs_self(si, fi, ni, window_size, keep_qv)
                    mask_mod_rand = FlexAttnFunc._get_random_mask_mod(si, fi, ni, window_size, keep_qv, needs_self)
                    sig_cache[sig] = FlexAttnFunc.compiled_create_block_mask(
                        mask_mod_rand, 1, 1, len(seq_ids), len(seq_ids), device=device, _compile=True)
                FlexAttnFunc.attention_mask_random[L] = sig_cache[sig]

        text_seq_ids = torch.arange(B)[:, None].expand(-1, 512).flatten()
        mask_mod_cross = FlexAttnFunc._get_cross_mask_mod(seq_ids.long().to(device), text_seq_ids.long().to(device))
        block_mask_cross = FlexAttnFunc.compiled_create_block_mask(
                mask_mod_cross, 1, 1, len(seq_ids), len(text_seq_ids), device=device, _compile=True
            )
        FlexAttnFunc.cross_attention_mask = block_mask_cross
    
    @staticmethod
    @torch.no_grad()
    def _get_cross_mask_mod(seq_ids, text_seq_ids):
        def seq_mask(
            b: torch.Tensor, h: torch.Tensor, q_idx: torch.Tensor, kv_idx: torch.Tensor
        ):
            return (seq_ids[q_idx] == text_seq_ids[kv_idx]) & (seq_ids[q_idx] >=0 ) & (text_seq_ids[kv_idx] >= 0)
        return seq_mask

    @staticmethod
    @torch.no_grad()
    def _get_cut_mask_mod(seq_ids, frame_ids, noise_ids, window_size):
        # layercut self-only mask = ORIGINAL full mask AND same-frame_id (= "only attend my own
        # block"). This is an ADDITIVE constraint on the layer dimension, NOT a rewrite of the
        # original mask.
        #
        # Reusing _get_mask_mod (not rebuilding partitions) guarantees the cut mask stays a SUBSET
        # of the original: the noise partition (noise2clean exclude_self `<`, no clean->noisy) is
        # preserved, so noisy NEVER peeks at same-block clean (teacher-forcing intact). The window
        # term becomes a no-op here (|frame_id_q - frame_id_kv| == 0 under same-frame_id), so passing
        # window_size only matches the original signature; it does not change cut semantics.
        full_mod = FlexAttnFunc._get_mask_mod(seq_ids, frame_ids, noise_ids, window_size)

        def block_self_mask(
            b: torch.Tensor, h: torch.Tensor, q_idx: torch.Tensor, kv_idx: torch.Tensor
        ):
            return (frame_ids[kv_idx] == frame_ids[q_idx])

        return and_masks(full_mod, block_self_mask)

    @staticmethod
    @torch.no_grad()
    def _build_random_keep(num_layers, seed):
        # random-cutoff control table: keep[layer, q_expert, kv_expert] bool, expert 0=video/1=action.
        # For each (layer, q_expert) randomly KEEP exactly one of {video-KV, action-KV} and CUT the
        # other = exactly-one-of-two = prune 50% of the (q_expert x kv_expert) connections.
        # DDP-safe: derived purely from `seed`
        # via per-(layer,q) torch.Generator (NO global/per-rank RNG) -> every rank builds the same
        # table. Same table is consumed by eval (WanAttention.forward), so train==eval by construction.
        keep = torch.zeros(num_layers, 2, 2, dtype=torch.bool)
        for L in range(num_layers):
            for q in range(2):
                g = torch.Generator().manual_seed(int(seed) * 1000 + L * 2 + q)
                kv_keep = int(torch.randint(0, 2, (1,), generator=g).item())  # 0=keep video, 1=keep action
                keep[L, q, kv_keep] = True
        return keep

    @staticmethod
    @torch.no_grad()
    def _get_random_mask_mod(seq_ids, frame_ids, noise_ids, window_size, keep_qv, needs_self):
        # random-cutoff mask for ONE layer = ORIGINAL full mask AND a per-(q_expert,kv_expert) keep.
        # expert = frame_id % 2 (even=video=0, odd=action=1; frame_id = chunk*2 + expert, see init_mask).
        # keep_qv is a [2,2] bool tensor (this layer's slice of random_keep). and_masks(full, ...)
        # guarantees random is a subset of full (same subset trick as layercut), so teacher-forcing noise partition
        # is preserved.
        #
        # STRICT cut + conditional self-fallback: we do NOT unconditionally keep self. We cut the kv-
        # expert(s) keep_qv says to cut, INCLUDING the query's own current block. Only a query that this
        # cut leaves with ZERO allowed KV (NaN) falls back to its own block. That "would be empty" flag
        # is `needs_self[q_idx]`, precomputed at COMPONENT granularity in init_mask (a query empties iff
        # its (frame_id,noise_id) component empties -- mask uses frame_id/noise_id/seq_id only, not
        # spatial h/w). So: keep = expert_keep OR (needs_self AND same_block). Matches eval's
        # keep.sum()==0 -> fall back to self.
        full_mod = FlexAttnFunc._get_mask_mod(seq_ids, frame_ids, noise_ids, window_size)
        keep_qv = keep_qv.to(seq_ids.device)
        needs_self = needs_self.to(seq_ids.device)

        def expert_keep_strict_or_fallback(
            b: torch.Tensor, h: torch.Tensor, q_idx: torch.Tensor, kv_idx: torch.Tensor
        ):
            q_expert = frame_ids[q_idx] % 2
            kv_expert = frame_ids[kv_idx] % 2
            same_block = (frame_ids[kv_idx] == frame_ids[q_idx])
            return keep_qv[q_expert, kv_expert] | (needs_self[q_idx] & same_block)

        return and_masks(full_mod, expert_keep_strict_or_fallback)

    @staticmethod
    @torch.no_grad()
    def _compute_needs_self(seq_ids, frame_ids, noise_ids, window_size, keep_qv):
        # Precompute, at COMPONENT granularity, which queries would be cut to ZERO allowed KV by keep_qv
        # (so they must fall back to self). A "component" = a unique (seq_id, frame_id, noise_id) triple
        # (all tokens sharing it have identical mask rows -- the mask never looks at spatial h/w). We
        # build the component x component "full-mask allows?" adjacency, AND the expert-keep, and flag
        # any q-component with no surviving kv. Returns needs_self[L] bool indexed by token (gathered
        # from the per-component flag). O(num_components^2), num_components ~ tens, so cheap.
        device = seq_ids.device
        keep_qv = keep_qv.to(device)
        # unique components (pad tokens have seq_id=-1; they get their own component, harmless).
        comp_key = torch.stack([seq_ids, frame_ids, noise_ids], dim=1)        # [L,3]
        uniq, inv = torch.unique(comp_key, dim=0, return_inverse=True)        # uniq [C,3], inv [L]
        c_seq, c_frame, c_noise = uniq[:, 0], uniq[:, 1], uniq[:, 2]          # [C] each
        C = uniq.shape[0]
        q_seq = c_seq[:, None];  k_seq = c_seq[None, :]                       # [C,C] broadcast
        q_frame = c_frame[:, None]; k_frame = c_frame[None, :]
        q_noise = c_noise[:, None]; k_noise = c_noise[None, :]
        # replicate full_mod (model.py _get_mask_mod) at component level:
        seq_ok = (q_seq == k_seq) & (q_seq >= 0) & (k_seq >= 0)
        clean2clean = (q_noise == 1) & (k_noise == 1) & (k_frame <= q_frame)
        noise2clean = (q_noise == 0) & (k_noise == 1) & (k_frame < q_frame)
        noise2noise = (q_noise == 0) & (k_noise == 0) & (k_frame == q_frame)
        win = (q_frame - k_frame).abs() <= window_size
        full = (clean2clean | noise2clean | noise2noise) & seq_ok & win       # [C,C] bool
        # expert-keep over components:
        q_exp = (c_frame % 2)[:, None]; k_exp = (c_frame % 2)[None, :]        # [C,C]
        ekeep = keep_qv[q_exp, k_exp]
        cut = full & ekeep                                                    # surviving after cut
        empty = ~cut.any(dim=1)                                              # [C] q-component cut to 0
        return empty[inv]                                                    # [L] gather back to tokens

    @staticmethod
    @torch.no_grad()
    def _get_mask_mod(seq_ids, frame_ids, noise_ids, window_size):
        def seq_mask(
            b: torch.Tensor, h: torch.Tensor, q_idx: torch.Tensor, kv_idx: torch.Tensor
        ):
            return (seq_ids[q_idx] == seq_ids[kv_idx]) & (seq_ids[q_idx] >=0 ) & (seq_ids[kv_idx] >= 0)
        
        def block_causal_mask(
            b: torch.Tensor, h: torch.Tensor, q_idx: torch.Tensor, kv_idx: torch.Tensor
        ):
            return (frame_ids[kv_idx] <= frame_ids[q_idx])
        
        def block_causal_mask_exclude_self(
            b: torch.Tensor, h: torch.Tensor, q_idx: torch.Tensor, kv_idx: torch.Tensor
        ):
            return (frame_ids[kv_idx] < frame_ids[q_idx])
        
        def block_self_mask(
            b: torch.Tensor, h: torch.Tensor, q_idx: torch.Tensor, kv_idx: torch.Tensor
        ):
            return (frame_ids[kv_idx] == frame_ids[q_idx])
        
        def clean2clean_mask(
                b: torch.Tensor, h: torch.Tensor, q_idx: torch.Tensor, kv_idx: torch.Tensor
        ):
            return (noise_ids[q_idx] == 1) & (noise_ids[kv_idx] == 1)
        
        def noise2clean_mask(
            b: torch.Tensor, h: torch.Tensor, q_idx: torch.Tensor, kv_idx: torch.Tensor
        ):
            return (noise_ids[q_idx] == 0) & (noise_ids[kv_idx] == 1)
        def noise2noise_mask(
            b: torch.Tensor, h: torch.Tensor, q_idx: torch.Tensor, kv_idx: torch.Tensor
        ):
            return (noise_ids[q_idx] == 0) & (noise_ids[kv_idx] == 0)
        
        def block_window_mask(
            b: torch.Tensor, h: torch.Tensor, q_idx: torch.Tensor, kv_idx: torch.Tensor, window_size: int
        ):
            return ((frame_ids[q_idx] - frame_ids[kv_idx]).abs() <= window_size)

        mask_list = []
        mask_list.append(and_masks(clean2clean_mask, block_causal_mask))
        mask_list.append(and_masks(noise2clean_mask, block_causal_mask_exclude_self))
        mask_list.append(and_masks(noise2noise_mask, block_self_mask))
        mask = or_masks(*mask_list)
        mask = and_masks(mask, seq_mask)
        mask = and_masks(mask, partial(block_window_mask, window_size=window_size))
        return mask
       
class WanTimeTextImageEmbedding(nn.Module):

    def __init__(
        self,
        dim,
        time_freq_dim,
        time_proj_dim,
        text_embed_dim,
        pos_embed_seq_len,
    ):
        super().__init__()

        self.timesteps_proj = Timesteps(num_channels=time_freq_dim,
                                        flip_sin_to_cos=True,
                                        downscale_freq_shift=0)
        self.time_embedder = TimestepEmbedding(in_channels=time_freq_dim,
                                               time_embed_dim=dim)
        self.act_fn = nn.SiLU()
        self.time_proj = nn.Linear(dim, time_proj_dim)
        self.text_embedder = PixArtAlphaTextProjection(text_embed_dim,
                                                       dim,
                                                       act_fn="gelu_tanh")

    def forward(
        self,
        timestep: torch.Tensor,
        dtype=None,
    ):
        B, L = timestep.shape
        timestep = timestep.reshape(-1)
        timestep = self.timesteps_proj(timestep)
        # time_embedder_dtype = next(iter(self.time_embedder.parameters())).dtype
        time_embedder_dtype = self.time_embedder.linear_1.weight.dtype
        if timestep.dtype != time_embedder_dtype and time_embedder_dtype != torch.int8:
            timestep = timestep.to(time_embedder_dtype)
        temb = self.time_embedder(timestep).to(dtype=dtype)
        timestep_proj = self.time_proj(self.act_fn(temb))
        return temb.reshape(B, L, -1), timestep_proj.reshape(B, L, -1)


class WanRotaryPosEmbed(nn.Module):
    def __init__(
        self,
        attention_head_dim: int,
        patch_size,
        max_seq_len: int,
        theta: float = 10000.0,
    ):
        super().__init__()

        self.attention_head_dim = attention_head_dim
        self.patch_size = patch_size
        self.max_seq_len = max_seq_len
        self.theta = theta

        self.f_dim = self.attention_head_dim - 2 * (self.attention_head_dim // 3)
        self.h_dim = self.attention_head_dim // 3
        self.w_dim = self.attention_head_dim // 3

        # Precompute and register buffers
        f_freqs_base, h_freqs_base, w_freqs_base = self._precompute_freqs_base()
        self.f_freqs_base = f_freqs_base
        self.h_freqs_base = h_freqs_base
        self.w_freqs_base = w_freqs_base

    def _precompute_freqs_base(self):
        # freqs_base = 1.0 / (theta ** (2k / dim))
        f_freqs_base = 1.0 / (self.theta**(torch.arange(
            0, self.f_dim, 2)[:(self.f_dim // 2)].double() / self.f_dim))
        h_freqs_base = 1.0 / (self.theta**(torch.arange(
            0, self.h_dim, 2)[:(self.h_dim // 2)].double() / self.h_dim))
        w_freqs_base = 1.0 / (self.theta**(torch.arange(
            0, self.w_dim, 2)[:(self.w_dim // 2)].double() / self.w_dim))
        return f_freqs_base, h_freqs_base, w_freqs_base

    def forward(self, grid_ids):
        with torch.no_grad():
            f_freqs = grid_ids[:, 0, :].unsqueeze(-1) * self.f_freqs_base.to(grid_ids.device)
            h_freqs = grid_ids[:, 1, :].unsqueeze(-1) * self.h_freqs_base.to(grid_ids.device)
            w_freqs = grid_ids[:, 2, :].unsqueeze(-1) * self.w_freqs_base.to(grid_ids.device)
            freqs = torch.cat([f_freqs, h_freqs, w_freqs], dim=-1).float()
            freqs_cis = torch.polar(torch.ones_like(freqs), freqs)

        return freqs_cis


class WanAttention(torch.nn.Module):
    _warned_no_cache = False   # one-time warning, see forward()

    def __init__(
        self,
        dim,
        heads=8,
        dim_head=64,
        eps=1e-5,
        dropout=0.0,
        cross_attention_dim_head=None,
        attn_mode='torch',
        layer_idx=None,
        layer_cutoff=None,
    ):
        super().__init__()
        # layercut (eval): store layer info so WanAttention.forward (the torch/KV-cache eval
        # path, NOT FlexAttnFunc) can re-apply the back-half cut mask at inference. The cut mask
        # is forward-time (not baked into weights); without re-applying it the checkpoint
        # runs as dense (full attention over weights trained under the cut). See the use_cut branch in forward().
        self.attn_mode = attn_mode
        self.layer_idx = layer_idx
        self.layer_cutoff = layer_cutoff
        self.is_cross = cross_attention_dim_head is not None
        if attn_mode == 'torch':
            self.attn_op = custom_sdpa
        elif attn_mode == 'flashattn':
            assert flash_attn_func is not None, \
                "attn_mode='flashattn' requires the flash-attn package (not installed)"
            self.attn_op = flash_attn_func
        elif attn_mode == 'flex':
            self.attn_op = FlexAttnFunc(cross_attention_dim_head is not None,
                                        layer_idx=layer_idx, layer_cutoff=layer_cutoff)
        else:
            raise ValueError(
                f"Unsupported attention mode: {attn_mode}, only support torch and flashattn"
            )
        # Fool-proof guard: layercut cut mask can only be re-applied on the torch (custom_sdpa)
        # path. If someone runs a layercut ckpt under flashattn for self-attn, the mask is
        # silently not applied. flex is fine (train path builds attention_mask_cut).
        if (layer_cutoff is not None) and (attn_mode == 'flashattn') \
                and (cross_attention_dim_head is None):
            import warnings
            warnings.warn(
                f"[layercut] layer_cutoff={layer_cutoff} but attn_mode='flashattn' cannot apply "
                f"the forward-time cut mask -> the checkpoint silently runs as dense! "
                f"layercut eval must use attn_mode='torch'.")
        # Same fool-proof guard for random-cutoff: only the torch path applies the random additive mask.
        if (FlexAttnFunc.pruning_mode == 'random') and (attn_mode == 'flashattn') \
                and (cross_attention_dim_head is None):
            import warnings
            warnings.warn(
                "[random-cutoff] pruning_mode='random' but attn_mode='flashattn' cannot apply "
                "the forward-time random mask -> the checkpoint silently runs as dense! "
                "random-cutoff eval must use attn_mode='torch'.")

        self.inner_dim = dim_head * heads
        self.heads = heads
        self.cross_attention_dim_head = cross_attention_dim_head
        self.kv_inner_dim = self.inner_dim if cross_attention_dim_head is None else cross_attention_dim_head * heads

        self.to_q = torch.nn.Linear(dim, self.inner_dim, bias=True)
        self.to_k = torch.nn.Linear(dim, self.kv_inner_dim, bias=True)
        self.to_v = torch.nn.Linear(dim, self.kv_inner_dim, bias=True)
        self.to_out = torch.nn.ModuleList([
            torch.nn.Linear(self.inner_dim, dim, bias=True),
            torch.nn.Dropout(dropout),
        ])
        self.norm_q = torch.nn.RMSNorm(dim_head * heads,
                                       eps=eps,
                                       elementwise_affine=True)
        self.norm_k = torch.nn.RMSNorm(dim_head * heads,
                                       eps=eps,
                                       elementwise_affine=True)
        self.attn_caches = {} if cross_attention_dim_head is None else None

    def clear_pred_cache(self, cache_name):
        if self.attn_caches is None or self.attn_caches.get(cache_name) is None:
            return
        cache = self.attn_caches[cache_name]
        is_pred = cache['is_pred']
        cache['mask'][is_pred] = False

    def clear_cache(self, cache_name):
        if self.attn_caches is None:
            return
        self.attn_caches[cache_name] = None

    def init_kv_cache(self, cache_name, total_tolen, num_head, head_dim,
                      device, dtype, batch_size):
        if self.attn_caches is None:
            return
        self.attn_caches[cache_name] = {
            'k':
            torch.empty([batch_size, total_tolen, num_head, head_dim],
                        device=device,
                        dtype=dtype),
            'v':
            torch.empty([batch_size, total_tolen, num_head, head_dim],
                        device=device,
                        dtype=dtype),
            'id':
            torch.full((total_tolen, ), -1, device=device),
            "mask":
            torch.zeros((total_tolen, ), dtype=torch.bool, device=device),
            "is_pred":
            torch.zeros((total_tolen, ), dtype=torch.bool, device=device),
            # random-cutoff (eval): per-slot expert (0=video, 1=action) so WanAttention.forward can
            # mask by (q_expert, kv_expert) using the same random_keep table as train. Default 0.
            "expert":
            torch.zeros((total_tolen, ), dtype=torch.long, device=device),
        }

    def allocate_slots(self, cache_name, key_size):
        cache = self.attn_caches[cache_name]
        mask = cache["mask"]
        ids = cache["id"]
        free = (~mask).nonzero(as_tuple=False).squeeze(-1)

        if free.numel() < key_size:
            used = mask.nonzero(as_tuple=False).squeeze(-1)

            used_ids = ids[used]
            order = torch.argsort(used_ids)
            need = key_size - free.numel()
            to_free = used[order[:need]]

            mask[to_free] = False
            ids[to_free] = -1
            free = (~mask).nonzero(as_tuple=False).squeeze(-1)

        assert free.numel() >= key_size
        return free[:key_size]

    def _next_cache_id(self, cache_name):
        ids = self.attn_caches[cache_name]['id']
        mask = self.attn_caches[cache_name]['mask']

        if mask.any():
            return ids[mask].max() + 1
        else:
            return torch.tensor(0, device=ids.device, dtype=ids.dtype)

    def update_cache(self, cache_name, key, value, is_pred, expert=0):
        cache = self.attn_caches[cache_name]

        key_size = key.shape[1]
        slots = self.allocate_slots(cache_name, key_size)

        new_id = self._next_cache_id(cache_name)

        cache['k'][:, slots] = key
        cache['v'][:, slots] = value
        cache['mask'][slots] = True
        cache['id'][slots] = new_id
        cache['is_pred'][slots] = is_pred
        cache['expert'][slots] = expert      # 0=video, 1=action (random-cutoff eval)
        return slots

    def restore_cache(self, cache_name, slots):
        self.attn_caches[cache_name]['mask'][slots] = False

    def forward(
        self,
        q,
        k,
        v,
        rotary_emb,
        update_cache=0,
        cache_name='pos',
        action_mode=False,
    ):
        kv_cache = self.attn_caches[
            cache_name] if (self.attn_caches is not None) and (cache_name in self.attn_caches) else None

        query, key, value = self.to_q(q), self.to_k(k), self.to_v(v)
        query = self.norm_q(query)
        query = query.unflatten(2, (self.heads, -1))
        key = self.norm_k(key)
        key = key.unflatten(2, (self.heads, -1))
        value = value.unflatten(2, (self.heads, -1))
        if rotary_emb is not None:

            def apply_rotary_emb(x, freqs):
                x_out = torch.view_as_complex(
                    x.to(torch.float64).reshape(x.shape[0], x.shape[1],
                                                x.shape[2], -1, 2))
                x_out = torch.view_as_real(x_out * freqs).flatten(3)
                return x_out.to(x.dtype)
            query = apply_rotary_emb(query, rotary_emb)
            key = apply_rotary_emb(key, rotary_emb)
        slots = None
        attn_mask = None
        if (kv_cache is None or kv_cache['k'] is None) and self.attn_mode == 'torch' and \
                (self.layer_cutoff is not None or FlexAttnFunc.pruning_mode == 'random') and not WanAttention._warned_no_cache \
                and not getattr(self, "structural_no_pool", False):   # structural_cut: layers >= cutoff own no pool on purpose
            WanAttention._warned_no_cache = True
            warnings.warn("[fusion] attention called without a KV cache: the fusion pattern is applied only in the cached "
                    "(autoregressive) path, this forward runs as dense")
        if kv_cache is not None and kv_cache['k'] is not None:
            slots = self.update_cache(cache_name,
                                      key,
                                      value,
                                      is_pred=(update_cache == 1),
                                      expert=(1 if action_mode else 0))
            key_pool = self.attn_caches[cache_name]['k']
            value_pool = self.attn_caches[cache_name]['v']
            mask = self.attn_caches[cache_name]['mask']
            valid = mask.nonzero(as_tuple=False).squeeze(-1)
            key = key_pool[:, valid]
            value = value_pool[:, valid]

            # layercut (eval): back-half self-attn layers (layer_idx >= layer_cutoff) attend ONLY
            # the slots this forward just wrote (the current chunk), reproducing train's
            # "same frame_id" cut (= same chunk + same expert). `slots` is the current chunk's
            # physical identity; everything older (history obs, history action, the just-generated
            # video when this is the action forward) has different slots -> masked out. History
            # still reaches these layers through the front-half (< cutoff) layers. Same predicate
            # as FlexAttnFunc (use_cut), gated to torch since only custom_sdpa accepts attn_mask.
            use_cut = (not self.is_cross) and (self.layer_cutoff is not None) \
                and (self.layer_idx is not None) and (self.layer_idx >= self.layer_cutoff) \
                and (self.attn_mode == 'torch')
            # random-cutoff (eval): this layer keeps only the kv-experts that random_keep[L, q_expert]
            # allows (the SAME table train used). q_expert = action_mode (this forward), per-slot
            # kv_expert from cache. NaN soft-guard: any query row left all-(-inf) (e.g. first chunk,
            # the kept kv-expert not yet in cache) falls back to its own block (slots = current chunk),
            # which is always present. (self is kept only as the fallback described below.)
            use_random = (not self.is_cross) and (FlexAttnFunc.pruning_mode == 'random') \
                and (FlexAttnFunc.random_keep is not None) and (self.layer_idx is not None) \
                and (self.attn_mode == 'torch')
            if use_cut:
                keep = torch.isin(valid, slots)              # [L_k] bool: which valid slots are this chunk
                neg_inf = torch.finfo(query.dtype).min
                attn_mask = torch.where(
                    keep,
                    torch.zeros((), dtype=query.dtype, device=query.device),
                    torch.full((), neg_inf, dtype=query.dtype, device=query.device),
                )[None, None, None, :]                       # [1,1,1,L_k] broadcasts to [B,H,L_q,L_k]
            elif use_random:
                # STRICT cut: this forward = one chunk, all query tokens share (q_expert, noise), so
                # the keep row is identical across them -> one decision for the whole chunk. Cut the
                # kv-expert(s) keep_qv says (INCLUDING this chunk's own expert). ONLY if that leaves
                # zero allowed KV (NaN) fall back to self (current chunk slots). Matches train's
                # needs_self (component-level "would be empty" -> keep self).
                q_expert = 1 if action_mode else 0
                kv_expert = self.attn_caches[cache_name]['expert'][valid]          # [L_k] long
                keep_qv = FlexAttnFunc.random_keep[self.layer_idx].to(valid.device)  # [2,2] bool
                keep = keep_qv[q_expert, kv_expert]                                # [L_k] bool
                if keep.sum() == 0:                          # cut to empty -> fall back to self only
                    keep = torch.isin(valid, slots)
                neg_inf = torch.finfo(query.dtype).min
                attn_mask = torch.where(
                    keep,
                    torch.zeros((), dtype=query.dtype, device=query.device),
                    torch.full((), neg_inf, dtype=query.dtype, device=query.device),
                )[None, None, None, :]

        if attn_mask is not None:
            hidden_states = self.attn_op(query, key, value, attn_mask=attn_mask)
        else:
            hidden_states = self.attn_op(query, key, value)

        if update_cache == 0:
            if kv_cache is not None and kv_cache['k'] is not None:
                self.restore_cache(cache_name, slots)

        hidden_states = hidden_states.flatten(2, 3)
        hidden_states = hidden_states.type_as(query)
        hidden_states = self.to_out[0](hidden_states)
        hidden_states = self.to_out[1](hidden_states)
        return hidden_states


class WanTransformerBlock(nn.Module):

    def __init__(
        self,
        dim,
        ffn_dim,
        num_heads,
        cross_attn_norm=False,
        eps=1e-6,
        attn_mode: str = "flashattn",
        layer_idx=None,
        layer_cutoff=None,
    ):
        super().__init__()
        self.attn_mode = attn_mode

        # 1. Self-attention (layercut applies here: back-half layers use self-only mask)
        self.norm1 = FP32LayerNorm(dim, eps, elementwise_affine=False)
        self.attn1 = WanAttention(
            dim=dim,
            heads=num_heads,
            dim_head=dim // num_heads,
            eps=eps,
            cross_attention_dim_head=None,
            attn_mode=attn_mode,
            layer_idx=layer_idx,
            layer_cutoff=layer_cutoff,
        )

        # 2. Cross-attention
        self.attn2 = WanAttention(
            dim=dim,
            heads=num_heads,
            dim_head=dim // num_heads,
            eps=eps,
            cross_attention_dim_head=dim // num_heads,
            attn_mode=attn_mode,
        )
        self.norm2 = FP32LayerNorm(
            dim, eps,
            elementwise_affine=True) if cross_attn_norm else nn.Identity()

        # 3. Feed-forward
        self.ffn = FeedForward(dim,
                               inner_dim=ffn_dim,
                               activation_fn="gelu-approximate")
        self.norm3 = FP32LayerNorm(dim, eps, elementwise_affine=False)

        self.scale_shift_table = nn.Parameter(
            torch.randn(1, 6, dim) / dim**0.5)

    def forward(
        self,
        hidden_states,
        encoder_hidden_states,
        temb,
        rotary_emb,
        update_cache=0,
        cache_name='pos',
        action_mode=False,
    ) -> torch.Tensor:
        temb_scale_shift_table = self.scale_shift_table[None] + temb.float()
        shift_msa, scale_msa, gate_msa, c_shift_msa, c_scale_msa, c_gate_msa = \
            rearrange(temb_scale_shift_table, 'b l n c -> b n l c').chunk(6, dim=1)
        shift_msa = shift_msa.squeeze(1)
        scale_msa = scale_msa.squeeze(1)
        gate_msa = gate_msa.squeeze(1)
        c_shift_msa = c_shift_msa.squeeze(1)
        c_scale_msa = c_scale_msa.squeeze(1)
        c_gate_msa = c_gate_msa.squeeze(1)
        # 1. Self-attention
        norm_hidden_states = (self.norm1(hidden_states.float()) *
                              (1. + scale_msa) +
                              shift_msa).type_as(hidden_states)
        attn_output = self.attn1(norm_hidden_states,
                                 norm_hidden_states,
                                 norm_hidden_states,
                                 rotary_emb,
                                 update_cache=update_cache,
                                 cache_name=cache_name,
                                 action_mode=action_mode)
        hidden_states = (hidden_states.float() +
                         attn_output * gate_msa).type_as(hidden_states)

        # 2. Cross-attention
        norm_hidden_states = self.norm2(
            hidden_states.float()).type_as(hidden_states)
        attn_output = self.attn2(norm_hidden_states,
                                 encoder_hidden_states,
                                 encoder_hidden_states,
                                 None,
                                 update_cache=0,
                                 cache_name=cache_name)
        hidden_states = hidden_states + attn_output

        # 3. Feed-forward
        norm_hidden_states = (self.norm3(hidden_states.float()) *
                              (1. + c_scale_msa) +
                              c_shift_msa).type_as(hidden_states)

        ff_output = self.ffn(norm_hidden_states)

        hidden_states = (hidden_states.float() +
                         ff_output.float() * c_gate_msa).type_as(hidden_states)
        return hidden_states


class WanTransformer3DModel(ModelMixin, ConfigMixin):
    r"""
    TODO
    """
    _supports_gradient_checkpointing = True
    _skip_layerwise_casting_patterns = [
                                        # "patch_embedding", 
                                        "patch_embedding_mlp",
                                        "condition_embedder", 
                                        'condition_embedder_action',
                                        "norm"]
    _no_split_modules = ["WanTransformerBlock"]
    _keep_in_fp32_modules = ["time_embedder", 
                             "scale_shift_table", 
                             "scale_shift_table_action",
                             "norm1", 
                             'action_norm1',
                             'text_norm1',
                             "norm2", 
                             'action_norm2',
                             'text_norm2',
                             "norm3",
                             'action_norm3',
                             'text_norm3'
                             ]
    _keys_to_ignore_on_load_unexpected = ["norm_added_q"]
    _repeated_blocks = ["WanTransformerBlock"]

    @register_to_config
    def __init__(self,
                 patch_size=[1, 2, 2],
                 num_attention_heads=24,
                 attention_head_dim=128,
                 in_channels=48,
                 out_channels=48,
                 action_dim=30,
                 text_dim=4096,
                 freq_dim=256,
                 ffn_dim=14336,
                 num_layers=30,
                 cross_attn_norm=True,
                 eps=1e-06,
                 rope_max_seq_len=1024,
                 pos_embed_seq_len=None,
                 attn_mode="torch",
                 layer_cutoff=None,
                 pruning_mode="none",
                 random_seed=42,
                 structural_cut=False):
        r"""
        TODO
        """
        super().__init__()
        self.patch_size = patch_size
        # structural_cut (evaluation, attn_mode='torch'): deployment counterpart of early-layer fusion. Under layer_cutoff
        # the self-attention layers >= cutoff attend ONLY the slots the current forward just wrote (use_cut in
        # WanAttention.forward), so nothing ever reads those layers' KV pools across forwards. With this flag
        # create_empty_cache allocates no pool for them: no writes, no history, and the layer attends its own K/V, the
        # identical key set the mask left visible. A cache-writing pass over observed frames (update_cache == 2) stops
        # before those layers (see forward). Registered like the other constructor arguments, but set by the server
        # (LINGBOT_STRUCTURAL_CUT=1) rather than by the checkpoint: the same checkpoint serves both paths.
        self.structural_cut = bool(structural_cut)
        if self.structural_cut:
            if layer_cutoff is None:
                raise ValueError("structural_cut=True requires layer_cutoff (it removes the KV pools of layers >= cutoff)")
            if attn_mode != "torch":
                raise ValueError("structural_cut is an evaluation (attn_mode='torch') feature")
        # Runtime switch: under structural_cut, stop cache-writing passes at layer_cutoff (see forward). deploy/bench.py
        # turns it off to measure that saving on its own.
        self.structural_skip_cache_write = self.structural_cut
        # random-cutoff control (vs layercut): build the [num_layers,2,2] keep table once from
        # random_seed and publish it (+ pruning_mode) to FlexAttnFunc ClassVars so BOTH train
        # (FlexAttnFunc.forward) and eval (WanAttention.forward) read the SAME table. @register_to_config
        # persists pruning_mode/random_seed to config.json -> eval from_pretrained auto-restores them
        # (zero plumbing, exactly like layer_cutoff). pruning_mode='none' -> no-op (bit-identical).
        FlexAttnFunc.pruning_mode = pruning_mode
        if pruning_mode == "random":
            FlexAttnFunc.random_keep = FlexAttnFunc._build_random_keep(num_layers, random_seed)
        else:
            FlexAttnFunc.random_keep = None
        FlexAttnFunc.attention_mask_random = {}
        self.num_attention_heads = num_attention_heads
        self.attention_head_dim = attention_head_dim
        inner_dim = num_attention_heads * attention_head_dim
        self.rope = WanRotaryPosEmbed(attention_head_dim, patch_size,
                                      rope_max_seq_len)
        self.patch_embedding_mlp = nn.Linear(
            in_channels * patch_size[0] * patch_size[1] * patch_size[2],
            inner_dim)
        self.action_embedder = nn.Linear(action_dim, inner_dim)
        self.condition_embedder = WanTimeTextImageEmbedding(
            dim=inner_dim,
            time_freq_dim=freq_dim,
            time_proj_dim=inner_dim * 6,
            text_embed_dim=text_dim,
            pos_embed_seq_len=pos_embed_seq_len,
        )
        self.condition_embedder_action = deepcopy(self.condition_embedder)

        self.blocks = nn.ModuleList([
            WanTransformerBlock(inner_dim,
                                ffn_dim,
                                num_attention_heads,
                                cross_attn_norm,
                                eps,
                                attn_mode=attn_mode,
                                layer_idx=i,
                                layer_cutoff=layer_cutoff) for i in range(num_layers)
        ])

        self.norm_out = FP32LayerNorm(inner_dim, eps, elementwise_affine=False)
        self.proj_out = nn.Linear(inner_dim,
                                  out_channels * math.prod(patch_size))
        self.action_proj_out = nn.Linear(inner_dim, action_dim)
        self.scale_shift_table = nn.Parameter(
            torch.randn(1, 2, inner_dim) / inner_dim**0.5)

    def clear_cache(self, cache_name):
        for block in self.blocks:
            block.attn1.clear_cache(cache_name)

    def clear_pred_cache(self, cache_name):
        for block in self.blocks:
            block.attn1.clear_pred_cache(cache_name)

    def create_empty_cache(self, cache_name, attn_window,
                           latent_token_per_chunk, action_token_per_chunk,
                           device, dtype, batch_size):
        total_tolen = (attn_window // 2) * latent_token_per_chunk + (
            attn_window // 2) * action_token_per_chunk
        n_alloc = 0
        for block in self.blocks:
            a = block.attn1
            cut = (self.structural_cut and a.layer_cutoff is not None
                   and a.layer_idx is not None and a.layer_idx >= a.layer_cutoff)
            a.structural_no_pool = cut   # read by WanAttention.forward: attending without a pool is intended here
            if cut:
                # No pool: WanAttention.forward then sees no cache for this layer and attends its own K/V only, the
                # same key set use_cut would have left unmasked.
                a.attn_caches.pop(cache_name, None)
                continue
            n_alloc += 1
            a.init_kv_cache(cache_name, total_tolen,
                            self.num_attention_heads,
                            self.attention_head_dim, device, dtype, batch_size)
        if self.structural_cut:
            logging.getLogger(__name__).info(
                "[structural_cut] KV pools allocated for %d/%d blocks (layers >= %s have none)",
                n_alloc, len(self.blocks), self.blocks[0].attn1.layer_cutoff)
    
    def _input_embed(self, latents, input_type='latent'):
        if input_type == 'latent':
            hidden_states = rearrange(
                latents,
                'b c (f p1) (h p2) (w p3) -> b (f h w) (c p1 p2 p3)',
                p1=self.patch_size[0],
                p2=self.patch_size[1],
                p3=self.patch_size[2])
            hidden_states = self.patch_embedding_mlp(hidden_states)
        elif input_type == 'action':
            hidden_states = rearrange(latents, 'b c f h w -> b (f h w) c')
            hidden_states = self.action_embedder(hidden_states)
        elif input_type == 'text':
            hidden_states = self.condition_embedder.text_embedder(latents)
        else:
            raise ValueError(f"Unsupported input type: {input_type}")
        return hidden_states

    def _time_embed(self, timesteps, H, W, dtype, action_mode=False):
        pach_scale_h, pach_scale_w = (1, 1) if action_mode else (
            self.patch_size[1], self.patch_size[2])
        latent_time_steps = torch.repeat_interleave(
            timesteps,
            (H // pach_scale_h) *
            (W // pach_scale_w), dim=1)  # L
        current_condition_embedder = self.condition_embedder_action if action_mode else self.condition_embedder
        temb, timestep_proj = current_condition_embedder(
            latent_time_steps, dtype=dtype)
        timestep_proj = timestep_proj.unflatten(2, (6, -1))  # B L 6 C
        return temb, timestep_proj

    def forward_train(self, input_dict):
        input_dict['latent_dict']['noisy_latents'] = input_dict['latent_dict']['noisy_latents'].to(torch.bfloat16)
        input_dict['latent_dict']['latent'] = input_dict['latent_dict']['latent'].to(torch.bfloat16)
        input_dict['action_dict']['noisy_latents'] = input_dict['action_dict']['noisy_latents'].to(torch.bfloat16)
        input_dict['action_dict']['latent'] = input_dict['action_dict']['latent'].to(torch.bfloat16)

        latent_dict = input_dict['latent_dict']
        action_dict = input_dict['action_dict']
        batch_size = latent_dict['noisy_latents'].shape[0]

        latent_hidden_states = self._input_embed(latent_dict['noisy_latents'], input_type='latent').flatten(0, 1)[None]
        action_hidden_states = self._input_embed(action_dict['noisy_latents'], input_type='action').flatten(0, 1)[None]
        text_hidden_states = self._input_embed(latent_dict["text_emb"], input_type='text')

        text_hidden_states = text_hidden_states.flatten(0, 1)[None]

        condition_latent_hidden_states = self._input_embed(latent_dict['latent'], input_type='latent').flatten(0, 1)[None]
        condition_action_hidden_states = self._input_embed(action_dict['latent'], input_type='action').flatten(0, 1)[None]

        hidden_states = torch.cat([latent_hidden_states, 
                                   condition_latent_hidden_states,
                                   action_hidden_states, 
                                   condition_action_hidden_states], dim=1)


        latent_grid_id = latent_dict['grid_id'].permute(1, 0, 2).flatten(1)[None]
        action_grid_id = action_dict['grid_id'].permute(1, 0, 2).flatten(1)[None]
        full_grid_id = torch.cat([latent_grid_id] * 2 + [action_grid_id] * 2, dim=2)

        rotary_emb = self.rope(full_grid_id)[:, :, None] 

        latent_time_steps = torch.cat(
            [latent_dict['timesteps'].flatten(0, 1), latent_dict['cond_timesteps'].flatten(0, 1)]
        )[None]
        action_time_steps = torch.cat(
            [action_dict['timesteps'].flatten(0, 1), action_dict['cond_timesteps'].flatten(0, 1)]
        )[None]
        latent_temb, latent_timestep_proj =self._time_embed(latent_time_steps, 
                        latent_dict['noisy_latents'].shape[-2], 
                        latent_dict['noisy_latents'].shape[-1], 
                        dtype=hidden_states.dtype, 
                        action_mode=False)
        action_temb, action_timestep_proj = self._time_embed(action_time_steps,
                        action_dict['noisy_latents'].shape[-2], 
                        action_dict['noisy_latents'].shape[-1], 
                        dtype=hidden_states.dtype, 
                        action_mode=True)
        temb = torch.cat([latent_temb, action_temb], dim=1)
        timestep_proj = torch.cat([latent_timestep_proj, action_timestep_proj], dim=1)

        total_length = hidden_states.shape[1]
        padded_length = (128 - total_length % 128) % 128
        hidden_states = F.pad(hidden_states, (0, 0, 0, padded_length))
        rotary_emb = F.pad(rotary_emb, (0, 0, 0, 0, 0, padded_length))
        temb = F.pad(temb, (0, 0, 0, padded_length))
        timestep_proj = F.pad(timestep_proj, (0, 0, 0, 0, 0, padded_length))

        split_list = [latent_hidden_states.shape[1], 
                      condition_latent_hidden_states.shape[1], 
                      action_hidden_states.shape[1], 
                      condition_action_hidden_states.shape[1],
                      padded_length]

        FlexAttnFunc.init_mask(latent_dict['noisy_latents'].shape,
                               action_dict['noisy_latents'].shape,
                               padded_length,
                               input_dict["chunk_size"],
                               window_size=input_dict['window_size'],
                               patch_size=self.patch_size,
                               device=hidden_states.device,
                               build_cut=(self.config.layer_cutoff is not None),
                               build_random=(getattr(self.config, 'pruning_mode', 'none') == 'random'),
                               num_layers=self.config.num_layers,
                               )

        for block in self.blocks:
            hidden_states = block(hidden_states,
                                         text_hidden_states,
                                         timestep_proj,
                                         rotary_emb,
                                         update_cache=False)
        temb_scale_shift_table = self.scale_shift_table[None] + temb[:, :, None, ...]
        shift, scale = rearrange(temb_scale_shift_table,
                                 'b l n c -> b n l c').chunk(2, dim=1)
        shift = shift.to(hidden_states.device).squeeze(1)
        scale = scale.to(hidden_states.device).squeeze(1)
        hidden_states = (self.norm_out(hidden_states.float()) *
                                (1. + scale) +
                                shift).type_as(hidden_states)
        latent_hidden_states, _, action_hidden_states, _, _ = torch.split(hidden_states, split_list, dim=1)
        latent_hidden_states = self.proj_out(latent_hidden_states)
        latent_hidden_states = rearrange(latent_hidden_states,
                                             '1 (b l) (n c) -> b (l n) c',
                                             n=math.prod(self.patch_size), b=batch_size)  #
        action_hidden_states = self.action_proj_out(action_hidden_states)
        action_hidden_states = rearrange(action_hidden_states,
                                             '1 (b l) c -> b l c',
                                             b=batch_size)  #

        return latent_hidden_states, action_hidden_states

    def forward(
        self,
        input_dict,
        update_cache=0,
        cache_name="pos",
        action_mode=False,
        train_mode=False,
    ):
        r"""
        Forward pass through the diffusion model

        Args:
            x (List[Tensor]):
                List of input video tensors, each with shape [C_in, F, H, W]
            t (Tensor):
                Diffusion timesteps tensor of shape [B]
            context (List[Tensor]):
                List of text embeddings each with shape [L, C]
            seq_len (`int`):
                Maximum sequence length for positional encoding
            y (List[Tensor], *optional*):
                Conditional video inputs for image-to-video mode, same shape as x

        Returns:
            List[Tensor]:
                List of denoised video tensors with original input shapes [C_out, F, H / 8, W / 8]
        """
        if train_mode:
            return self.forward_train(input_dict)
        if action_mode:  # action input emb
            latent_hidden_states = rearrange(input_dict['noisy_latents'],
                                             'b c f h w -> b (f h w) c')
            latent_hidden_states = self.action_embedder(
                latent_hidden_states)  # B L1 C
        else:  # latent input emb
            latent_hidden_states = rearrange(
                input_dict['noisy_latents'],
                'b c (f p1) (h p2) (w p3) -> b (f h w) (c p1 p2 p3)',
                p1=self.patch_size[0],
                p2=self.patch_size[1],
                p3=self.patch_size[2])
            latent_hidden_states = self.patch_embedding_mlp(
                latent_hidden_states)
        text_hidden_states = self.condition_embedder.text_embedder(
            input_dict["text_emb"])  # B L2 C

        latent_grid_id = input_dict['grid_id']
        rotary_emb = self.rope(latent_grid_id)[:, :, None]  # 1 L 1 C
        pach_scale_h, pach_scale_w = (1, 1) if action_mode else (
            self.patch_size[1], self.patch_size[2])

        latent_time_steps = torch.repeat_interleave(
            input_dict['timesteps'],
            (input_dict['noisy_latents'].shape[-2] // pach_scale_h) *
            (input_dict['noisy_latents'].shape[-1] // pach_scale_w), dim=1)  # L
        current_condition_embedder = self.condition_embedder_action if action_mode else self.condition_embedder
        temb, timestep_proj = current_condition_embedder(
            latent_time_steps, dtype=latent_hidden_states.dtype)
        timestep_proj = timestep_proj.unflatten(2, (6, -1))  # B L 6 C

        # structural_cut: a pass over OBSERVED frames or executed actions (update_cache == 2, from
        # VA_Server._compute_kv_cache) runs only for its K/V writes (the caller discards the output) and blocks >=
        # layer_cutoff own no KV pool. From there on
        # the pass changes nothing, so it stops before them: the caches, and therefore every later prediction, are the
        # same as running all blocks.
        stop_at = (self.config.layer_cutoff
                   if (update_cache == 2 and self.structural_cut and self.structural_skip_cache_write)
                   else None)
        for i, block in enumerate(self.blocks):
            if stop_at is not None and i >= stop_at:
                if not getattr(self, "_structural_stop_logged", False):
                    self._structural_stop_logged = True
                    logging.getLogger(__name__).info(
                        "[structural_cut] cache-writing passes stop before block %d (blocks >= %d own no pool)",
                        stop_at, stop_at)
                return None
            latent_hidden_states = block(latent_hidden_states,
                                         text_hidden_states,
                                         timestep_proj,
                                         rotary_emb,
                                         update_cache=update_cache,
                                         cache_name=cache_name,
                                         action_mode=action_mode)
        temb_scale_shift_table = self.scale_shift_table[None] + temb[:, :, None, ...]
        shift, scale = rearrange(temb_scale_shift_table,
                                 'b l n c -> b n l c').chunk(2, dim=1)
        shift = shift.to(latent_hidden_states.device).squeeze(1)
        scale = scale.to(latent_hidden_states.device).squeeze(1)
        latent_hidden_states = (self.norm_out(latent_hidden_states.float()) *
                                (1. + scale) +
                                shift).type_as(latent_hidden_states)

        if action_mode:
            latent_hidden_states = self.action_proj_out(latent_hidden_states)
        else:
            latent_hidden_states = self.proj_out(latent_hidden_states)
            latent_hidden_states = rearrange(latent_hidden_states,
                                             'b l (n c) -> b (l n) c',
                                             n=math.prod(self.patch_size))  #

        return latent_hidden_states


if __name__ == '__main__':
    model = WanTransformer3DModel(patch_size=[1, 2, 2],
                                  num_attention_heads=24,
                                  attention_head_dim=128,
                                  in_channels=48,
                                  out_channels=48,
                                  action_dim=30,
                                  text_dim=4096,
                                  freq_dim=256,
                                  ffn_dim=14336,
                                  num_layers=30,
                                  cross_attn_norm=True,
                                  eps=1e-6,
                                  rope_max_seq_len=1024,
                                  pos_embed_seq_len=None,
                                  attn_mode="torch")
    print(model)
