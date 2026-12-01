"""CPU checks for the structural KV-cache cut of LingBot-VA (deployment under early-layer fusion; no data, no GPU).

    python tests/test_structural_cut.py

  1. structural_cut requires layer_cutoff and attn_mode='torch'.
  2. create_empty_cache allocates KV pools only for layers < layer_cutoff; the cut layers keep none.
  3. A cache-writing pass over observed frames (update_cache=2) stops before layer_cutoff and returns None; with
     structural_skip_cache_write=False it runs every block. The pools of layers < cutoff are written either way.
  4. A prediction pass (update_cache=1) runs the cut layers without a pool: no error, no "attention called without a
     KV cache" warning, finite output. clear_pred_cache / clear_cache tolerate the missing pools.
  5. Same outputs as the mask: with identical weights, a model with pools everywhere (layers >= cutoff masked to the
     current chunk) and the structural model agree on a write / denoise / predict / clear / write / predict sequence
     in both the video and the action path.
"""
import os
import sys
import warnings

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

import torch  # noqa: E402

from wan_va.modules.model import WanAttention, WanTransformer3DModel  # noqa: E402

NUM_LAYERS, CUT = 4, 2
B, F, H, W, TXT = 1, 1, 4, 4, 3            # one latent frame of 4x4 -> 2x2 = 4 tokens with patch_size [1, 2, 2]
L = F * (H // 2) * (W // 2)


def build(**kw):
    args = dict(patch_size=[1, 2, 2], num_attention_heads=2, attention_head_dim=24, in_channels=48, out_channels=48,
                action_dim=30, text_dim=16, freq_dim=16, ffn_dim=64, num_layers=NUM_LAYERS, cross_attn_norm=True, eps=1e-6,
                rope_max_seq_len=64, attn_mode="torch", layer_cutoff=CUT)
    args.update(kw)
    return WanTransformer3DModel(**args).eval()


def inputs(frame=0, seed=0):
    """Video-path input: one latent frame with frame index `frame` (4 tokens)."""
    torch.manual_seed(seed)
    grid = torch.stack([torch.full((L,), float(frame)), torch.arange(L) // 2, torch.arange(L) % 2]).long()[None]   # [B, 3, L]
    return {"noisy_latents": torch.randn(B, 48, F, H, W), "timesteps": torch.full((B, F), 500.0),
            "text_emb": torch.randn(B, TXT, 16), "grid_id": grid}


A = 2   # action tokens per call


def action_inputs(frame=0, seed=0):
    """Action-path input: A action tokens (action_mode=True: [B, action_dim, A, 1, 1], one token per frame slot)."""
    torch.manual_seed(seed)
    grid = torch.stack([torch.full((A,), float(frame)), torch.zeros(A), torch.zeros(A)]).long()[None]
    return {"noisy_latents": torch.randn(B, 30, A, 1, 1), "timesteps": torch.full((B, A), 300.0),
            "text_emb": torch.randn(B, TXT, 16), "grid_id": grid}


def pools(model, name="pos"):
    return [i for i, blk in enumerate(model.blocks)
            if blk.attn1.attn_caches.get(name) is not None and blk.attn1.attn_caches[name].get("k") is not None]


def main():
    # 1. validation
    for kw in (dict(structural_cut=True, layer_cutoff=None), dict(structural_cut=True, attn_mode="flex")):
        try:
            build(**kw)
        except ValueError:
            pass
        else:
            raise AssertionError(f"structural_cut accepted with {kw}")
    print("1. structural_cut refuses layer_cutoff=None and attn_mode='flex' ✓")

    # 2. pools
    model = build(structural_cut=True)
    assert model.structural_cut and model.structural_skip_cache_write
    model.create_empty_cache("pos", attn_window=4, latent_token_per_chunk=L, action_token_per_chunk=2,
                             device=torch.device("cpu"), dtype=torch.float32, batch_size=B)
    assert pools(model) == list(range(CUT)), pools(model)
    dense = build(structural_cut=False)
    dense.create_empty_cache("pos", attn_window=4, latent_token_per_chunk=L, action_token_per_chunk=2,
                             device=torch.device("cpu"), dtype=torch.float32, batch_size=B)
    assert pools(dense) == list(range(NUM_LAYERS))
    print(f"2. KV pools: structural_cut -> layers {pools(model)} of {NUM_LAYERS}; without -> all ✓")

    # 3. cache-writing pass
    with torch.no_grad():
        out = model(inputs(), update_cache=2, cache_name="pos")
    assert out is None, type(out)
    written = [int(model.blocks[i].attn1.attn_caches["pos"]["mask"].sum()) for i in range(CUT)]
    assert all(n == L for n in written), written
    model.structural_skip_cache_write = False
    model.clear_cache("pos")
    model.create_empty_cache("pos", attn_window=4, latent_token_per_chunk=L, action_token_per_chunk=2,
                             device=torch.device("cpu"), dtype=torch.float32, batch_size=B)
    with torch.no_grad():
        out_full = model(inputs(), update_cache=2, cache_name="pos")
    assert torch.is_tensor(out_full) and torch.isfinite(out_full).all()
    model.structural_skip_cache_write = True
    print(f"3. update_cache=2: returns None before block {CUT} (pools of layers < {CUT} hold {written} slots); "
          "with structural_skip_cache_write=False runs every block ✓")

    # 4. prediction pass through cut layers without a pool
    WanAttention._warned_no_cache = False
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with torch.no_grad():
            pred = model(inputs(), update_cache=1, cache_name="pos")
    fusion_warnings = [str(w.message) for w in caught if "[fusion]" in str(w.message)]
    assert not fusion_warnings, fusion_warnings
    assert torch.is_tensor(pred) and torch.isfinite(pred).all(), pred
    model.clear_pred_cache("pos")
    model.clear_cache("pos")
    print("4. update_cache=1 runs layers >= cutoff without a pool: no error, no '[fusion]' warning, finite output; "
          "clear_pred_cache / clear_cache fine ✓")

    # 5. same outputs as the mask (identical weights, fp32)
    torch.manual_seed(1)
    mask_m = build(structural_cut=False)
    struct_m = build(structural_cut=True)
    struct_m.load_state_dict(mask_m.state_dict())
    outs = {}
    for name, m in (("mask", mask_m), ("struct", struct_m)):
        m.create_empty_cache("pos", attn_window=4, latent_token_per_chunk=L, action_token_per_chunk=A,
                             device=torch.device("cpu"), dtype=torch.float32, batch_size=B)
        o = []
        with torch.no_grad():
            m(inputs(frame=0), update_cache=2, cache_name="pos")                                   # observed chunk 0
            o.append(m(inputs(frame=1, seed=1), update_cache=0, cache_name="pos"))                 # a video denoising step
            o.append(m(inputs(frame=1, seed=1), update_cache=1, cache_name="pos"))                 # the video prediction, kept
            o.append(m(action_inputs(frame=1, seed=2), update_cache=0, cache_name="pos", action_mode=True))   # an action step
            o.append(m(action_inputs(frame=1, seed=2), update_cache=1, cache_name="pos", action_mode=True))   # the action prediction
            m.clear_pred_cache("pos")
            m(inputs(frame=1, seed=3), update_cache=2, cache_name="pos")                           # observed chunk 1
            m(action_inputs(frame=1, seed=4), update_cache=2, cache_name="pos", action_mode=True)  # executed actions
            o.append(m(inputs(frame=2, seed=5), update_cache=1, cache_name="pos"))
            o.append(m(action_inputs(frame=2, seed=6), update_cache=1, cache_name="pos", action_mode=True))
        outs[name] = o
    diffs = [float((a - b).abs().max()) for a, b in zip(outs["mask"], outs["struct"])]
    assert max(diffs) < 1e-4, diffs
    print(f"5. mask vs structural on the same weights, 6 video / action outputs: max |d| = {max(diffs):.1e} ✓")
    print("all checks passed")


if __name__ == "__main__":
    main()
