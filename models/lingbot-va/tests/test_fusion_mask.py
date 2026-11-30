"""CPU checks for the fusion patterns of LingBot-VA (no data, no GPU; needs the training environment for the imports).

    python tests/test_fusion_mask.py

  1. layer_cutoff wiring: with layer_cutoff=None no self-attention op uses the restricted mask (the native path);
     with layer_cutoff=N exactly the self-attention ops of layers >= N do; cross-attention never does.
  2. The restricted BlockMask is only built on demand (None until init_mask(build_cut=True)).
  3. pruning_mode='random': the keep table has one kept key expert per (layer, query expert) and nothing else; it is
     deterministic, seed-dependent and identical on every rank by construction. The seed-42 table is the mask of the
     paper's random arms; the seed-7 table is a second pinned reference (not a paper run) that guards the generator.
  4. The three fields are persisted by the model config (save_config -> config.json), which is how an evaluation
     server restores the pattern a checkpoint was trained with.
"""
import os
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

import torch  # noqa: E402

from wan_va.modules.model import FlexAttnFunc, WanTransformer3DModel  # noqa: E402

NUM_LAYERS, CUT = 6, 3
# kept key expert (0 = video, 1 = action) per layer, for video queries and for action queries, 30 layers.
# 42 = the paper's random arms (the default); 7 = a second reference table, only to pin the generator.
PAPER_TABLES = {
    42: ("001110001111101100000111101110", "100101101011001011001100101010"),
    7: ("111101101001011110110000011110", "001011110000001010111111101111"),
}


def build(layer_cutoff=None, pruning_mode="none", random_seed=42):
    return WanTransformer3DModel(
        patch_size=[1, 2, 2], num_attention_heads=2, attention_head_dim=8, in_channels=48, out_channels=48,
        action_dim=30, text_dim=16, freq_dim=16, ffn_dim=32, num_layers=NUM_LAYERS, cross_attn_norm=True, eps=1e-6,
        rope_max_seq_len=64, attn_mode="flex", layer_cutoff=layer_cutoff, pruning_mode=pruning_mode,
        random_seed=random_seed,
    )


def uses_cut(attn_op):  # the gate of FlexAttnFunc.forward
    return (not attn_op.is_cross) and attn_op.layer_cutoff is not None and attn_op.layer_idx is not None \
        and attn_op.layer_idx >= attn_op.layer_cutoff


def check(name, ok):
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}")
    return ok


def main():
    ok = True
    print("1. layer_cutoff wiring")
    dense = build(None)
    ok &= check("layer_cutoff=None: no self-attention op restricted",
                not any(uses_cut(b.attn1.attn_op) for b in dense.blocks))
    cut = build(CUT)
    ok &= check(f"layer_cutoff={CUT}: exactly layers >= {CUT} restricted",
                [uses_cut(b.attn1.attn_op) for b in cut.blocks] == [i >= CUT for i in range(NUM_LAYERS)])
    ok &= check("cross-attention never restricted", not any(uses_cut(b.attn2.attn_op) for b in cut.blocks))

    print("2. restricted mask built on demand")
    ok &= check("FlexAttnFunc.attention_mask_cut is None before init_mask", FlexAttnFunc.attention_mask_cut is None)

    print("3. random keep table")
    build(None, "random", 42)
    keep = FlexAttnFunc.random_keep
    ok &= check(f"pruning_mode published: {FlexAttnFunc.pruning_mode}", FlexAttnFunc.pruning_mode == "random")
    ok &= check(f"table shape {tuple(keep.shape)} == ({NUM_LAYERS}, 2, 2) bool", tuple(keep.shape) == (NUM_LAYERS, 2, 2) and keep.dtype == torch.bool)
    ok &= check("exactly one key expert kept per (layer, query expert)", bool((keep.sum(-1) == 1).all()))
    full = FlexAttnFunc._build_random_keep(30, 42)
    ok &= check("30 layers: 30/60 of the (query expert, key expert) pairs kept", int(full.sum()) == 60 and full.numel() == 120)
    ok &= check("deterministic", torch.equal(full, FlexAttnFunc._build_random_keep(30, 42)))
    ok &= check("seed-dependent", not torch.equal(full, FlexAttnFunc._build_random_keep(30, 43)))
    for seed, (video_q, action_q) in PAPER_TABLES.items():
        table = FlexAttnFunc._build_random_keep(30, seed)
        got_v = "".join(str(int(table[L, 0].nonzero().item())) for L in range(30))
        got_a = "".join(str(int(table[L, 1].nonzero().item())) for L in range(30))
        what = "the paper's table" if seed == 42 else "the reference table"
        ok &= check(f"seed {seed} reproduces {what}", (got_v, got_a) == (video_q, action_q))
        if (got_v, got_a) != (video_q, action_q):
            print(f"       video queries  got {got_v}\n       action queries got {got_a}")
    build(None, "none", 42)
    ok &= check("pruning_mode='none' clears the table", FlexAttnFunc.pruning_mode == "none" and FlexAttnFunc.random_keep is None)

    print("4. config persistence")
    with tempfile.TemporaryDirectory() as d:
        build(CUT, "none", 42).save_config(d)
        c1 = WanTransformer3DModel.load_config(d)
        build(None, "random", 7).save_config(d)
        c2 = WanTransformer3DModel.load_config(d)
    ok &= check(f"early: config.json has layer_cutoff={c1.get('layer_cutoff')} pruning_mode={c1.get('pruning_mode')}",
                c1.get("layer_cutoff") == CUT and c1.get("pruning_mode") == "none")
    ok &= check(f"random: config.json has pruning_mode={c2.get('pruning_mode')} random_seed={c2.get('random_seed')}",
                c2.get("layer_cutoff") is None and c2.get("pruning_mode") == "random" and c2.get("random_seed") == 7)

    print("\nfusion_mask", "PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
