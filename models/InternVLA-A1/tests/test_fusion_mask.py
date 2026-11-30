"""Checks for lerobot.policies.InternVLA_A1_3B.fusion_mask (CPU; needs torch and transformers, no checkpoint).

    python tests/test_fusion_mask.py

  1. early: layers >= N remove Act->Und, Act->Gen and Gen->Und and nothing else; N = 14 removes 42 of 140 blocks.
  2. random: 42 of the 84 Act blocks (at most two per layer) and one Gen block per layer, deterministic, seed-dependent;
     the seed-42 arrays are the mask of the paper's random arms (pinned); seed 7 is a second pinned reference.
  3. The pre-softmax training modifier and the post-softmax evaluation modifiers give the same attention probabilities
     on the Act and Gen query rows (one joint matrix vs one forward per expert).
  4. The patched eager attention kernel applies a weight modifier (masked columns get probability 0, rows sum to 1) and
     can be unpatched; sequence lengths are recorded from the embedding calls.
"""
import os
import sys
import types

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "src"))

import torch  # noqa: E402
from transformers.models.qwen3_vl import modeling_qwen3_vl  # noqa: E402

from lerobot.policies.InternVLA_A1_3B.fusion_mask import (  # noqa: E402
    FusionSpec, SequenceLengths, build_skip_arrays, capture_sequence_lengths, make_act_weight_modifier,
    make_gen_weight_modifier, make_training_score_modifier, patch_eager_attention, removed_blocks,
    unpatch_eager_attention,
)

NL = 28
# The arrays of the paper's random arms (seed 42) and a second reference (seed 7): 1 = block removed in that layer.
PINNED = {
    42: dict(skip_und="0000110010111111000100101000", skip_gen="1010011100010110110010111011",
             skip_act="1110001110101001101011000010", skip_und_for_gen="0001111100101011101001100111",
             skip_gen_for_gen="1110000011010100010110011000"),
    7: dict(skip_und="1000001110010111110110101011", skip_gen="1001110101110010100000001100",
            skip_act="0100011011101001000011010111", skip_und_for_gen="1110000100010010100001101111",
            skip_gen_for_gen="0001111011101101011110010000"),
}


def bits(arr):
    return "".join(str(int(b)) for b in arr)


def check(name, ok):
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}")
    return ok


def main():
    ok = True
    print("1. early-layer fusion")
    early = build_skip_arrays(FusionSpec("early", 14), NL)
    cut = [L >= 14 for L in range(NL)]
    ok &= check("layers >= 14: Act->Und, Act->Gen, Gen->Und removed; Act->Act, Gen->Gen kept",
                early["skip_und"] == cut and early["skip_gen"] == cut and early["skip_und_for_gen"] == cut
                and not any(early["skip_act"]) and not any(early["skip_gen_for_gen"]))
    b = removed_blocks(early)
    ok &= check(f"N=14 removes {b['total']}/{b['total_blocks']} blocks (Act {b['act']}/{b['act_total']}, Gen {b['gen']}/{b['gen_total']})",
                (b["total"], b["act"], b["gen"], b["cross"]) == (42, 28, 14, 42))
    ok &= check("N=28 removes nothing, N=0 removes every cross-expert block",
                removed_blocks(build_skip_arrays(FusionSpec("early", 28), NL))["total"] == 0
                and removed_blocks(build_skip_arrays(FusionSpec("early", 0), NL))["cross"] == 84)
    ok &= check("dense removes nothing", removed_blocks(build_skip_arrays(FusionSpec("dense"), NL))["total"] == 0)

    print("2. random")
    r42 = build_skip_arrays(FusionSpec("random", seed=42), NL)
    b = removed_blocks(r42)
    ok &= check(f"seed 42 removes {b['act']}/84 Act blocks and {b['gen']}/56 Gen blocks (70/140)", (b["act"], b["gen"]) == (42, 28))
    ok &= check("at most two Act blocks per layer, exactly one Gen block per layer",
                all(r42["skip_und"][L] + r42["skip_gen"][L] + r42["skip_act"][L] <= 2 for L in range(NL))
                and all(r42["skip_und_for_gen"][L] != r42["skip_gen_for_gen"][L] for L in range(NL)))
    ok &= check("deterministic", build_skip_arrays(FusionSpec("random", seed=42), NL) == r42)
    ok &= check("seed-dependent", build_skip_arrays(FusionSpec("random", seed=43), NL) != r42)
    ok &= check("random ignores fusion_layers", build_skip_arrays(FusionSpec("random", 3, 42), NL) == r42)
    for seed, want in PINNED.items():
        got = {k: bits(v) for k, v in build_skip_arrays(FusionSpec("random", seed=seed), NL).items()}
        what = "the paper's arrays" if seed == 42 else "the reference arrays"
        ok &= check(f"seed {seed} reproduces {what}", got == want)
        if got != want:
            for k in want:
                print(f"       {k:17s} got {got[k]} want {want[k]}")
    for bad in ("layercut", "none", "threshold"):
        try:
            FusionSpec(bad)
            ok &= check(f"mode {bad!r} rejected", False)
        except ValueError:
            ok &= check(f"mode {bad!r} rejected", True)

    print("3. training (pre-softmax, joint) == evaluation (post-softmax, per expert)")
    torch.manual_seed(0)
    L_und, L_gen, L_act, B, H = 5, 3, 4, 2, 2
    L_total = L_und + L_gen + L_act
    lengths = SequenceLengths()
    lengths.L_und, lengths.L_gen, lengths.L_act = L_und, L_gen, L_act
    # the joint block-causal layout: Und rows see Und keys, Gen rows see Und+Gen, Act rows see everything
    base = torch.zeros(1, 1, L_total, L_total)
    base[:, :, :L_und, L_und:] = float("-inf")
    base[:, :, L_und:L_und + L_gen, L_und + L_gen:] = float("-inf")
    worst = 0.0
    for spec in (FusionSpec("early", 14), FusionSpec("random", seed=42)):
        skip = build_skip_arrays(spec, NL)
        train_mod = make_training_score_modifier(lengths, skip)
        act_mod, gen_mod = make_act_weight_modifier(lengths, skip), make_gen_weight_modifier(lengths, skip)
        for L in range(NL):
            module = types.SimpleNamespace(_layer_idx=L)
            scores = torch.randn(B, H, L_total, L_total) + base
            p_train = torch.softmax(train_mod(scores, module), dim=-1)
            p_act = act_mod(torch.softmax(scores[:, :, L_und + L_gen:, :], dim=-1), module)
            p_gen = gen_mod(torch.softmax(scores[:, :, L_und:L_und + L_gen, :L_und + L_gen], dim=-1), module)
            worst = max(worst, (p_train[:, :, L_und + L_gen:, :] - p_act).abs().max().item(),
                        (p_train[:, :, L_und:L_und + L_gen, :L_und + L_gen] - p_gen).abs().max().item(),
                        (p_train[:, :, :L_und, :] - torch.softmax(scores[:, :, :L_und, :], dim=-1)).abs().max().item())
    ok &= check(f"max |difference| over all layers of both patterns = {worst:.2e} (want < 1e-5)", worst < 1e-5)

    print("4. patched kernel and length capture")
    original = modeling_qwen3_vl.eager_attention_forward
    patch_eager_attention()
    skip = build_skip_arrays(FusionSpec("early", 14), NL)
    module = types.SimpleNamespace(_layer_idx=20, num_key_value_groups=1, training=False,
                                   _attn_weight_modifier=make_act_weight_modifier(lengths, skip))
    q = torch.randn(B, H, L_act, 8)
    k = torch.randn(B, H, L_total, 8)
    v = torch.randn(B, H, L_total, 8)
    out, probs = modeling_qwen3_vl.eager_attention_forward(module, q, k, v, None, 8 ** -0.5)
    ok &= check("layer 20 Act rows: Und and Gen columns zero, rows renormalised",
                probs[:, :, :, :L_und + L_gen].abs().max().item() == 0.0
                and (probs.sum(-1) - 1).abs().max().item() < 1e-5 and out.shape == (B, L_act, H, 8))
    unpatch_eager_attention()
    ok &= check("unpatch restores the original kernel", modeling_qwen3_vl.eager_attention_forward is original)

    class FakeModel:
        def embed_prefix(self, n):
            return None, torch.ones(1, n, dtype=torch.bool), None

        def embed_middle(self, n):
            return None, torch.ones(1, n, dtype=torch.bool), None

        def embed_suffix(self, n):
            return None, torch.ones(1, n, dtype=torch.bool), None

    fake, rec = FakeModel(), SequenceLengths()
    capture_sequence_lengths(fake, rec)
    capture_sequence_lengths(fake, rec)   # idempotent
    fake.embed_prefix(246), fake.embed_middle(96), fake.embed_suffix(51)
    ok &= check(f"recorded {rec.as_dict()}", rec.as_dict() == {"L_und": 246, "L_gen": 96, "L_act": 51})

    print("\nfusion_mask", "PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
