"""Checks for fusion_mask (expert-connectivity sparsification of the pi0.5 action expert).

usage: python tests/fusion_mask_check.py --skip-integration                              # mask-construction unit tests (CPU)
       TORCHDYNAMO_DISABLE=1 python tests/fusion_mask_check.py --ckpt <pytorch ckpt dir>   # + GPU integration checks
"""
import argparse
import os
import sys

if "--compiled" not in sys.argv:
    os.environ.setdefault("TORCHDYNAMO_DISABLE", "1")  # sample_actions is torch.compile'd; keep the test eager unless --compiled
import numpy as np
import torch

import openpi.models_pytorch.pi0_pytorch as pi0_pt
from openpi.models_pytorch import fusion_mask as fm

L = 18


def unit_tests():
    early9 = fm.FusionSpec("early", 9)
    rd7 = fm.FusionSpec("random", 9, 7)
    assert early9.removed_blocks == {l: "cross" for l in range(9, L)}, early9.removed_blocks
    assert rd7.removed_blocks == fm.FusionSpec("random", 9, 7).removed_blocks, "random not deterministic"
    assert len(rd7.removed_blocks) == L, "random must remove exactly one block in EVERY layer"
    assert sorted(rd7.removed_blocks) == list(range(L))
    assert rd7.removed_blocks != fm.FusionSpec("random", 9, 42).removed_blocks, "seed has no effect"
    assert rd7.removed_blocks == fm.FusionSpec("random", 3, 7).removed_blocks, "random must ignore fusion_layers"

    # The budget is seed-independent (one block per layer = half of the native blocks); the cross/within split
    # and the trailing run of cross cuts (= Und layers left unused, FusionSpec.unused_und_layers) are not.
    rd42 = fm.FusionSpec("random", 9, 42)
    assert rd42.removed_blocks == {
        0: "cross", 1: "within", 2: "cross", 3: "cross", 4: "cross", 5: "within", 6: "cross", 7: "cross", 8: "cross",
        9: "within", 10: "cross", 11: "cross", 12: "cross", 13: "cross", 14: "within", 15: "cross", 16: "within", 17: "within",
    }, rd42.removed_blocks
    assert rd42.unused_und_layers == 0 and rd7.unused_und_layers == 4 and early9.unused_und_layers == L - 9
    for bad in ("layercut", "none", "keep"):
        try:
            fm.FusionSpec(bad)
            raise AssertionError(f"mode={bad} must be rejected")
        except ValueError:
            pass
    print("[unit] removed_blocks ok:", rd7.describe())

    B, P, S = 2, 37, 50
    pad = torch.ones(B, P + S, dtype=torch.bool)
    pad[0, 3:5] = False  # some prefix padding in sample 0
    att = torch.tensor([0] * P + [1] + [0] * (S - 1))[None].expand(B, -1)
    full = pi0_pt.make_att_2d_masks(pad, att)  # training path [B,N,N]
    den = torch.cat(
        [pad[:, None, :P].expand(B, S, P), pi0_pt.make_att_2d_masks(pad[:, P:], att[:, P:])], dim=2
    )  # denoise path [B,S,P+S]
    assert torch.equal(full[:, P:, :], den), "test fixture: train suffix rows != denoise rows"

    dense = fm.FusionSpec("dense")
    assert fm.apply_fusion_mask(full, P, S, dense) is full, "dense spec must return the input object"
    early18 = fm.apply_fusion_mask(full, P, S, fm.FusionSpec("early", 18))
    assert early18.shape == (L, B, P + S, P + S) and torch.equal(early18, full[None].expand(L, -1, -1, -1)), "early18 must be a no-op"

    for spec in (early9, rd7, rd42, fm.FusionSpec("early", 0), fm.FusionSpec("random", 0, 1)):
        tr = fm.apply_fusion_mask(full, P, S, spec)
        de = fm.apply_fusion_mask(den, P, S, spec)
        assert tr.shape == (L, B, P + S, P + S) and de.shape == (L, B, S, P + S), (tr.shape, de.shape)
        assert torch.equal(tr[:, :, P:, :], de), f"{spec.mode}: train-path suffix rows != denoise-path rows"
        assert torch.equal(tr[:, :, :P, :], full[None, :, :P, :].expand(L, -1, -1, -1)), "Und (prefix) rows modified"
        assert bool(tr[:, :, P:, :].any(-1).all()), "an Action query row lost all keys"
        for layer, block in spec.removed_blocks.items():
            if block == "cross":
                assert not tr[layer, :, P:, :P].any(), "cross block not removed"
                assert torch.equal(tr[layer, :, P:, P:], full[:, P:, P:]), "within block touched by a cross cut"
            else:
                assert torch.equal(tr[layer, :, P:, :P], full[:, P:, :P]), "cross block touched by a within cut"
                assert not tr[layer, :, P:, P:].any(), "within cut must remove the whole action block (incl. diagonal)"
        untouched = [l for l in range(L) if l not in spec.removed_blocks]
        for layer in untouched:
            assert torch.equal(tr[layer], full), f"layer {layer} modified but not in spec"
    print("[unit] apply_fusion_mask train/denoise consistency ok")

    # reverse assertion: removing blocks must change the mask
    assert not torch.equal(fm.apply_fusion_mask(full, P, S, early9), early18), "early9 identical to the dense mask"
    print("[unit] ALL OK")


def _to_torch_obs(cfg, batch_size, device):
    import jax
    from openpi.models import model as _model

    obs = cfg.model.fake_obs(batch_size)
    act = cfg.model.fake_act(batch_size)
    conv = lambda x: torch.from_numpy(np.asarray(x)).to(device)  # noqa: E731
    d = jax.tree.map(conv, obs.to_dict())
    # the pytorch data loader delivers channels-first images; preprocess_observation_pytorch restores that layout
    d["image"] = {k: v.permute(0, 3, 1, 2).contiguous() for k, v in d["image"].items()}
    obs_t = _model.Observation.from_dict(d)
    return obs_t, conv(act)


def integration(ckpt, device="cuda", dump=None, compare=None):
    import safetensors.torch
    from openpi.training import config as _config

    cfg = _config.get_config("pi05_libero")  # any pi05 config works: only its model config is used here
    model = pi0_pt.PI0Pytorch(cfg.model).to(device)
    safetensors.torch.load_model(model, os.path.join(ckpt, "model.safetensors"), device=device)
    model.eval()
    compiled = os.environ.get("TORCHDYNAMO_DISABLE", "1") != "1"
    if compiled:
        # serving compiles sample_actions with mode="max-autotune"; re-wrap in default mode so each spec's
        # recompilation takes ~1 min instead of a long autotune sweep (same dynamo graph, only kernel choice differs)
        orig = getattr(model.sample_actions, "_torch_dynamo_orig_callable", None)
        if orig is not None:
            model.sample_actions = torch.compile(orig, mode="default")
    obs, act = _to_torch_obs(cfg, 2, device)
    g = torch.Generator(device=device).manual_seed(0)
    noise = torch.randn(act.shape, generator=g, device=device)
    time = torch.full((act.shape[0],), 0.5, device=device)
    act_noise = torch.randn(act.shape, generator=g, device=device)

    def run(spec):
        fm.set_spec(spec)
        with torch.no_grad():
            torch.manual_seed(0)  # training-path image augmentation draws random crops
            loss = model(obs, act, noise=noise, time=time).float().mean().item()
            torch.manual_seed(0)
            acts = model.sample_actions(device, obs, noise=act_noise, num_steps=3).float().cpu()
        return loss, acts

    out = {}
    specs = [
        ("dense", fm.FusionSpec("dense")),
        ("dense2", fm.FusionSpec("dense")),
        ("early18", fm.FusionSpec("early", 18)),
        ("early9", fm.FusionSpec("early", 9)),
        ("rd7", fm.FusionSpec("random", 9, 7)),
        ("early0", fm.FusionSpec("early", 0)),
    ]
    if compiled:
        specs = [s for s in specs if s[0] in ("dense", "dense2", "early18", "early9", "rd7")]
    for name, spec in specs:
        out[name] = run(spec)
        print(f"[integ] {name:7s} loss={out[name][0]:.6f} act[0,0,:4]={out[name][1][0, 0, :4].tolist()}")

    def same(a, b):
        return out[a][0] == out[b][0] and torch.equal(out[a][1], out[b][1])

    def dist(a, b):
        return (out[a][1] - out[b][1]).abs().max().item()

    assert same("dense", "dense2"), "non-deterministic baseline"
    assert same("dense", "early18"), f"5-D mask plumbing changed numerics: maxdiff={dist('dense','early18')}"
    assert not same("dense", "early9"), "early9 has no effect (the mask is not reaching the attention!)"
    assert not same("dense", "rd7"), "random (seed 7) has no effect"
    assert not same("early9", "rd7"), "early9 == random"
    print("[integ] maxdiff dense-vs-early9=%.4g dense-vs-rd7=%.4g%s" % (dist("dense", "early9"), dist("dense", "rd7"), "" if "early0" not in out else " dense-vs-early0=%.4g" % dist("dense", "early0")))
    if dump:
        torch.save({k: (v[0], v[1]) for k, v in out.items()}, dump)
        print("[integ] dumped", dump)
    if compare:
        ref = torch.load(compare)
        for k in out:
            if k not in ref:
                continue
            md = (out[k][1] - ref[k][1]).abs().max().item()
            assert md < 1e-1, f"{k}: compiled vs eager maxdiff {md}"  # bf16 kernel differences over 10 denoise steps x 18 layers
            print(f"[integ] {k:7s} vs reference maxdiff={md:.3e} ok")
    print("[integ] ALL OK (compiled=%s)" % (os.environ.get("TORCHDYNAMO_DISABLE", "1") != "1"))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", default=None, help="PyTorch checkpoint dir (contains model.safetensors) for the GPU integration checks")
    p.add_argument("--skip-integration", action="store_true")
    p.add_argument("--compiled", action="store_true", help="leave torch.compile on (serving path); pair with --compare")
    p.add_argument("--dump", default=None, help="save per-spec (loss, actions) to this .pt")
    p.add_argument("--compare", default=None, help="compare against a dump from the other mode")
    a = p.parse_args()
    unit_tests()
    if not a.skip_integration:
        assert a.ckpt, "--ckpt <pytorch checkpoint dir> is required unless --skip-integration"
        integration(a.ckpt, dump=a.dump, compare=a.compare)
