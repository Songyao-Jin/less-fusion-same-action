"""
Per-layer regression test for layercut (single process, no git stash needed).

Runs the SAME input through two models that share identical weights:
  - model_none : layer_cutoff=None  (original behavior)
  - model_cut  : layer_cutoff=CUT   (front layers < CUT untouched, back >= CUT cut)

Hooks every transformer block's OUTPUT and compares per layer:
  #2 front-half (L <  CUT): max_diff must be 0.0  (bit-identical to original)
  #4 back-half  (L >= CUT): output must DIFFER     (cut actually changed something)
  #1 no-op is implied: with CUT large enough that no layer is cut, all layers match.

Usage: python tests/test_layercut_perlayer.py (GPU)
"""
import sys
import os
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import torch
from wan_va.utils.utils import get_mesh_id
from wan_va.modules.model import WanTransformer3DModel

SEED = 1234
DEV = "cuda"
NUM_LAYERS = 6
CUT = 3   # layers 0,1,2 front (untouched) ; 3,4,5 back (cut)


def build(layer_cutoff):
    torch.manual_seed(SEED)   # identical init -> identical weights across both builds
    kwargs = dict(
        patch_size=[1, 2, 2], num_attention_heads=2, attention_head_dim=128,
        in_channels=48, out_channels=48, action_dim=30, text_dim=64,
        freq_dim=64, ffn_dim=256, num_layers=NUM_LAYERS, cross_attn_norm=True,
        eps=1e-6, rope_max_seq_len=128, attn_mode="flex",
    )
    return WanTransformer3DModel(**kwargs, layer_cutoff=layer_cutoff).to(DEV).to(torch.bfloat16).eval()


def make_input(B=1, C=48, F=4, H=8, W=8, A_dim=30, chunk_size=2, window_size=16):
    g = torch.Generator().manual_seed(SEED)
    rnd = lambda *s: torch.randn(*s, generator=g)
    lat = dict(
        noisy_latents=rnd(B, C, F, H, W), latent=rnd(B, C, F, H, W),
        grid_id=get_mesh_id(F, H // 2, W // 2, t=0, action=False)[None].repeat(B, 1, 1),
        timesteps=torch.randint(0, 1000, (B, F), generator=g).float(),
        cond_timesteps=torch.zeros(B, F), text_emb=rnd(B, 512, 64))
    act = dict(
        noisy_latents=rnd(B, A_dim, F, 1, 1), latent=rnd(B, A_dim, F, 1, 1),
        grid_id=get_mesh_id(F, 1, 1, t=1, action=True)[None].repeat(B, 1, 1),
        timesteps=torch.randint(0, 1000, (B, F), generator=g).float(),
        cond_timesteps=torch.zeros(B, F), text_emb=rnd(B, 512, 64),
        actions_mask=torch.ones(B, A_dim, F, 1, 1).bool())
    return dict(latent_dict=lat, action_dict=act, chunk_size=chunk_size, window_size=window_size)


def to_dev(d, keep={"actions_mask"}):
    for k, v in d.items():
        if torch.is_tensor(v):
            if v.is_floating_point() and k not in keep:
                v = v.to(torch.bfloat16)
            d[k] = v.to(DEV)
        elif isinstance(v, dict):
            to_dev(v)
    return d


def run_with_hooks(model, inp):
    outs = {}
    handles = []
    for i, blk in enumerate(model.blocks):
        def hook(mod, args, output, idx=i):
            t = output[0] if isinstance(output, tuple) else output
            outs[idx] = t.detach().float().cpu()
        handles.append(blk.register_forward_hook(hook))
    with torch.no_grad():
        model(inp, train_mode=True)
    for h in handles:
        h.remove()
    return outs


def main():
    inp = to_dev(make_input())
    m_none = build(None)
    m_cut = build(CUT)
    # sanity: weights identical (same seed init)
    for (na, pa), (nb, pb) in zip(m_none.named_parameters(), m_cut.named_parameters()):
        assert na == nb and torch.equal(pa, pb), f"weight mismatch at {na}"
    print(f"weights identical across both models  (num_layers={NUM_LAYERS}, CUT={CUT})\n")

    o_none = run_with_hooks(m_none, inp)
    o_cut = run_with_hooks(m_cut, inp)

    fails = []
    for i in range(NUM_LAYERS):
        d = (o_none[i] - o_cut[i]).abs().max().item()
        if i < CUT:
            ok = (d == 0.0)
            tag = "FRONT (must be 0)"
            if not ok: fails.append(f"front layer {i} diff={d:.3e}")
        else:
            ok = (d > 0.0)
            tag = "BACK  (must differ)"
            if not ok: fails.append(f"back layer {i} unchanged (cut had no effect)")
        print(f"  layer {i}  {tag:20s}  max_diff={d:.3e}  {'OK' if ok else 'FAIL'}")

    print()
    if fails:
        print("FAIL:", fails); sys.exit(1)
    print("PER-LAYER REGRESSION PASSED  (front-half bit-identical, back-half changed)")


if __name__ == "__main__":
    main()
