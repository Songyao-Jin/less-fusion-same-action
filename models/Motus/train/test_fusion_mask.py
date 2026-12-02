#!/usr/bin/env python
"""Checks for train/fusion_mask.py (no GPU, no model: pure mask algebra).

    python train/test_fusion_mask.py

  1. layout_from_config reproduces models/motus.py for both benchmarks (RoboTwin 360/21, LIBERO 360/37).
  2. early (fusion_layers=15) removes exactly the two cross-expert blocks of every expert on layers >= 15
     and nothing on layers < 15, with the LIBERO row boundaries.
  3. The wrong L_a (RoboTwin's 21 on a LIBERO sequence) produces a DIFFERENT mask, i.e. the test can see
     the bug it guards against.
  4. random: 45/90 blocks per expert, <= 2 per (layer, expert) row, deterministic, seed-dependent; the seed-42
     and seed-7 masks are pinned by hash as generator references.
  4b. random_cross (Appendix F.2): 30 of each expert's 60 cross-expert blocks, within-expert blocks never removed,
     90 blocks in total = the early-half budget; seed-42 and seed-7 masks pinned by hash.
  5. No query row is entirely -inf and softmax has no NaN, in any mode, on all 30 layers.
  6. The fusion record: describe_fusion / same_pattern (dense ignores the numbers, early compares fusion_layers,
     random / random_cross compare the seed and differ from each other).
  7. fusion.json round trip for all four modes (null for the unused parameter), lookup from the pytorch_model dir,
     the checkpoint_step_N dir, the weights file or the json itself; a malformed record raises.
  8. resolve_fusion: auto -> the record (dense without one); explicit flags must agree (error) or win under
     on_conflict="override"; missing numbers come from the record, else 15 / 42.
  9. The evaluation copy inference/robotwin/Motus/fusion_mask.py is byte-identical to train/fusion_mask.py.
"""

from __future__ import annotations

import hashlib
import json
import sys
import tempfile
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from fusion_mask import (  # noqa: E402
    FUSION_JSON, K_MODES, NUM_LAYERS, Q_EXPERTS, SELF_REGION,
    build_early_cell_mask, build_random_cell_mask, build_random_cross_cell_mask, describe_fusion, make_modifier,
    layout_from_config, read_fusion_json, resolve_fusion, same_pattern, write_fusion_json,
)

ROBOTWIN_COMMON = {"num_video_frames": 8, "video_action_freq_ratio": 2, "video_height": 384, "video_width": 320}
LIBERO_COMMON = {"num_video_frames": 8, "video_action_freq_ratio": 4, "video_height": 384, "video_width": 320}
L_U = 210          # a plausible Qwen3-VL token count; the exact value does not matter
FUSION_LAYERS, SEED = 15, 42
# sha256 over the sorted "layer:q:k" list of removed blocks: two pinned generator references.
REFERENCE_HASHES = {
    42: "dc444ea37538d4df80272378641e8384751a87edf6a0e24d55b1c4d7a3f8616f",
    7: "2445ff4d82c74121da851a600ab3eb5b28dcfb9e52032f2a29f5956c131beb0f",
}
# random_cross: seed 42 is the mask of the paper's Appendix F.2 arm; seed 7 a second pinned reference.
REFERENCE_HASHES_CROSS = {
    42: "f5bd95a931fb999667cbaf98e62aca7b92c6deeedfe6baf777107c66a63c6c62",
    7: "c721ba409df30c8a53eb28062366ee51685c73bf9b2e9c104ffbf460cd99c52c",
}


class FakeAttn:
    def __init__(self, layer_idx: int):
        self._layer_idx = layer_idx


def apply(modifier, layer_idx: int, L_total: int) -> torch.Tensor:
    mod = FakeAttn(layer_idx)
    scores = torch.zeros(1, 2, L_total, L_total)      # 0 everywhere -> -inf marks the mask
    out = modifier(scores, mod)
    assert getattr(mod, "_observed_L_total", None) == L_total, "hook did not record L_total"
    return out[0, 0]


def mask_hash(cell_mask) -> str:
    removed = sorted(f"{L}:{q}:{k}" for (L, q, k), v in cell_mask.items() if v)
    return hashlib.sha256("\n".join(removed).encode()).hexdigest()


def check(name: str, ok: bool) -> bool:
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}")
    return ok


def raises(fn) -> bool:
    try:
        fn()
    except ValueError:
        return True
    return False


def main() -> None:
    ok = True
    print("1. layout_from_config")
    ok &= check(f"RoboTwin -> {layout_from_config(ROBOTWIN_COMMON)} == (360, 21)",
                layout_from_config(ROBOTWIN_COMMON) == (360, 21))
    ok &= check(f"LIBERO   -> {layout_from_config(LIBERO_COMMON)} == (360, 37)",
                layout_from_config(LIBERO_COMMON) == (360, 37))

    L_v, L_a = layout_from_config(LIBERO_COMMON)
    L_total = L_v + L_a + L_U
    rows = {"Qv": (0, L_v), "Qa": (L_v, L_v + L_a), "Qu": (L_v + L_a, L_total)}
    cols = {"V": (0, L_v), "A": (L_v, L_v + L_a), "U": (L_v + L_a, L_total)}

    print(f"2. early fusion_layers={FUSION_LAYERS} on L_total={L_total} (= {L_v} + {L_a} + {L_U})")
    early = make_modifier(build_early_cell_mask(FUSION_LAYERS), L_v=L_v, L_a=L_a)
    front, back = apply(early, FUSION_LAYERS - 1, L_total), apply(early, FUSION_LAYERS, L_total)
    ok &= check("layer 14 untouched (no -inf anywhere)", torch.isfinite(front).all().item())
    good = True
    for q, (r0, r1) in rows.items():
        for k, (c0, c1) in cols.items():
            blk = back[r0:r1, c0:c1]
            want_removed = k != SELF_REGION[q]
            got_removed = torch.isinf(blk).all().item()
            got_kept = torch.isfinite(blk).all().item()
            if got_removed != want_removed or got_kept == want_removed:
                good = False
                print(f"       layer {FUSION_LAYERS} {q}->{k}: removed={got_removed} want={want_removed}")
    ok &= check("layer 15: every cross-expert block -inf, every within-expert block kept", good)
    ok &= check("action rows are [360, 397) -- last action token 396 is masked, und token 397 is not",
                bool(torch.isinf(back[396, 0]).item() and torch.isfinite(back[397, 397]).item()
                     and torch.isinf(back[396, 397]).item()))

    print("3. wrong L_a must be detectable (RoboTwin 21 on a LIBERO sequence)")
    wrong = apply(make_modifier(build_early_cell_mask(FUSION_LAYERS), L_v=L_v, L_a=21), FUSION_LAYERS, L_total)
    ok &= check("mask with L_a=21 differs from mask with L_a=37",
                not torch.equal(torch.isinf(wrong), torch.isinf(back)))
    ok &= check("with L_a=21, action tokens 381..396 are misclassified as und rows",
                bool(torch.isfinite(wrong[396, 397]).item()))

    print(f"4. random seed={SEED}")
    m1, m2, m3 = build_random_cell_mask(SEED), build_random_cell_mask(SEED), build_random_cell_mask(SEED + 1)
    per_expert = {q: sum(1 for L in range(NUM_LAYERS) for k in K_MODES if m1[(L, q, k)]) for q in Q_EXPERTS}
    ok &= check(f"per-expert removed {per_expert} == 45/90 each", all(v == 45 for v in per_expert.values()))
    ok &= check("<= 2 removed per (layer, expert) row",
                all(sum(m1[(L, q, k)] for k in K_MODES) <= 2 for L in range(NUM_LAYERS) for q in Q_EXPERTS))
    ok &= check("same seed -> identical mask", m1 == m2)
    ok &= check("different seed -> different mask", m1 != m3)
    for seed, ref in REFERENCE_HASHES.items():
        ok &= check(f"seed {seed} reproduces the pinned reference mask (hash {ref[:12]}...)",
                    mask_hash(build_random_cell_mask(seed)) == ref)

    print(f"4b. random_cross seed={SEED}")
    c1, c2, c3 = build_random_cross_cell_mask(SEED), build_random_cross_cell_mask(SEED), build_random_cross_cell_mask(SEED + 1)
    per_cross = {q: sum(1 for L in range(NUM_LAYERS) for k in K_MODES if c1[(L, q, k)]) for q in Q_EXPERTS}
    ok &= check(f"per-expert removed {per_cross} == 30/60 cross-expert blocks each (90 total = early-half budget)",
                all(v == 30 for v in per_cross.values()))
    ok &= check("no within-expert block removed",
                not any(c1[(L, q, SELF_REGION[q])] for L in range(NUM_LAYERS) for q in Q_EXPERTS))
    ok &= check("same seed -> identical mask; different seed -> different mask", c1 == c2 and c1 != c3)
    for seed, ref in REFERENCE_HASHES_CROSS.items():
        ok &= check(f"seed {seed} reproduces the pinned reference mask (hash {ref[:12]}...)",
                    mask_hash(build_random_cross_cell_mask(seed)) == ref)

    print("5. NaN safety (every query row keeps >= 1 finite key)")
    rnd = make_modifier(m1, L_v=L_v, L_a=L_a)
    cross = make_modifier(c1, L_v=L_v, L_a=L_a)
    both_ok = True
    for name, mod in (("early", early), ("random", rnd), ("random_cross", cross)):
        for L in range(NUM_LAYERS):
            out = apply(mod, L, L_total)
            if not torch.isfinite(out).any(dim=-1).all().item():
                both_ok = False
                print(f"       {name} layer {L}: a row is entirely -inf")
            if not torch.isfinite(torch.softmax(out.float(), dim=-1)).all().item():
                both_ok = False
                print(f"       {name} layer {L}: softmax produced NaN")
    ok &= check("no all -inf row and no NaN after softmax, all 30 layers, all modes", both_ok)

    print("6. fusion record: describe_fusion / same_pattern")
    ok &= check("describe strings", (describe_fusion("dense"), describe_fusion("early", 15), describe_fusion("random_cross", None, 42))
                == ("dense", "early(fusion_layers=15)", "random_cross(seed=42)"))
    ok &= check("dense ignores the numbers", same_pattern("dense", 3, 1, "dense", 15, 42))
    ok &= check("early compares fusion_layers", same_pattern("early", 15, 1, "early", 15, 42) and not same_pattern("early", 15, 42, "early", 12, 42))
    ok &= check("random compares the seed", same_pattern("random", 15, 42, "random", 3, 42) and not same_pattern("random", 15, 42, "random", 15, 7))
    ok &= check("random != random_cross with the same seed", not same_pattern("random", 15, 42, "random_cross", 15, 42))

    print("7. fusion.json round trip and lookup")
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        step = tmp / "checkpoint_step_15000"
        pm = step / "pytorch_model"
        pm.mkdir(parents=True)
        (pm / "mp_rank_00_model_states.pt").write_bytes(b"\0")
        for mode, layers, seed in (("dense", None, None), ("early", 15, None), ("random", None, 42), ("random_cross", None, 7)):
            write_fusion_json(pm, mode, layers, seed, note="test")
            raw = json.loads((pm / FUSION_JSON).read_text())
            rec = read_fusion_json(pm)
            ok &= check(f"{mode}: written (null for unused) and read back",
                        (raw["fusion"], raw["fusion_layers"], raw["random_seed"], raw["num_layers"]) == (mode, layers, seed, NUM_LAYERS)
                        and raw["format"] == "less-fusion/fusion-v1"
                        and (rec["fusion"], rec["fusion_layers"], rec["random_seed"]) == (mode, layers, seed))
        (step / "pytorch_model_0.bin").write_bytes(b"\0")   # the trainer's save hook writes this next to pytorch_model/
        for p in (pm, step, pm / "mp_rank_00_model_states.pt", pm / FUSION_JSON, step / "pytorch_model_0.bin"):
            ok &= check(f"lookup via {p.relative_to(tmp)}", read_fusion_json(p)["fusion"] == "random_cross")
        ok &= check("no record -> None", read_fusion_json(tmp) is None)
        (pm / FUSION_JSON).write_text(json.dumps({"fusion": "ealry"}))
        ok &= check("malformed mode raises", raises(lambda: read_fusion_json(pm)))
        (pm / FUSION_JSON).write_text(json.dumps({"fusion": "early", "fusion_layers": None}))
        ok &= check("early without fusion_layers raises", raises(lambda: read_fusion_json(pm)))

        print("8. resolve_fusion")
        write_fusion_json(pm, "early", 12)
        ok &= check("auto + record -> the record", resolve_fusion("auto", None, None, pm) == ("early", 12, 42, "fusion.json"))
        ok &= check("auto + checkpoint_step dir -> the record", resolve_fusion("auto", None, None, step)[:2] == ("early", 12))
        ok &= check("auto + no record -> dense / default", resolve_fusion("auto", None, None, tmp) == ("dense", 15, 42, "default"))
        ok &= check("auto + no path -> dense", resolve_fusion("auto", None, None, None)[0] == "dense")
        ok &= check("explicit early fills fusion_layers from the record", resolve_fusion("early", None, None, pm) == ("early", 12, 42, "flags"))
        ok &= check("explicit early 12 agrees", resolve_fusion("early", 12, None, pm)[3] == "flags")
        ok &= check("explicit early 15 vs record 12 -> error", raises(lambda: resolve_fusion("early", 15, None, pm)))
        ok &= check("explicit dense vs record -> error", raises(lambda: resolve_fusion("dense", None, None, pm)))
        ok &= check("on_conflict=override: the flags win", resolve_fusion("random", None, 7, pm, on_conflict="override") == ("random", 15, 7, "flags"))
        ok &= check("auto + --fusion_layers 15 vs record 12 -> error", raises(lambda: resolve_fusion("auto", 15, None, pm)))
        ok &= check("explicit + no record -> as given with the defaults", resolve_fusion("random_cross", None, None, tmp) == ("random_cross", 15, 42, "flags"))
        ok &= check("unknown mode refused", raises(lambda: resolve_fusion("layercut", None, None, pm)))
        ok &= check("unknown on_conflict refused", raises(lambda: resolve_fusion("early", 12, None, pm, on_conflict="overide")))
        write_fusion_json(pm, "random_cross", None, 42)
        ok &= check("random vs a random_cross record -> error", raises(lambda: resolve_fusion("random", None, 42, pm)))
        ok &= check("random_cross takes the seed from the record", resolve_fusion("random_cross", None, None, pm) == ("random_cross", 15, 42, "flags"))

    print("9. evaluation copy is byte-identical")
    train_copy = HERE / "fusion_mask.py"
    eval_copy = HERE.parent / "inference" / "robotwin" / "Motus" / "fusion_mask.py"
    ok &= check(f"{eval_copy.relative_to(HERE.parent)} == train/fusion_mask.py",
                eval_copy.is_file() and eval_copy.read_bytes() == train_copy.read_bytes())

    print("\nfusion_mask", "PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
