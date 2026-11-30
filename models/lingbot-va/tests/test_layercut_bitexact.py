"""
Bit-exact no-op test: run forward_train once and save the output tensor.
Run it on this code with layer_cutoff=None and on the upstream code, then compare the two saved outputs:
max_diff must be 0 (the fusion plumbing is a no-op under the native pattern).

Usage:
  python tests/test_layercut_bitexact.py modified   # this code      -> $OUT_DIR/layercut_out_modified.pt
  python tests/test_layercut_bitexact.py original   # upstream code  -> $OUT_DIR/layercut_out_original.pt
  python tests/test_layercut_bitexact.py compare    # compares the two (OUT_DIR defaults to /tmp)
"""
import sys, os
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import torch
from wan_va.utils.utils import get_mesh_id

SEED = 1234
DEV = "cuda"
TAG = sys.argv[1] if len(sys.argv) > 1 else "modified"


def build_model():
    from wan_va.modules.model import WanTransformer3DModel
    # Use realistic head_dim=128 so FlexAttention's torch.compile kernels work
    # (small head_dims break the compiled flex kernel; that is a flex limitation,
    #  not related to the layercut change).
    kwargs = dict(
        patch_size=[1, 2, 2], num_attention_heads=2, attention_head_dim=128,
        in_channels=48, out_channels=48, action_dim=30, text_dim=64,
        freq_dim=64, ffn_dim=256, num_layers=2, cross_attn_norm=True,
        eps=1e-6, rope_max_seq_len=128, attn_mode="flex",
    )
    try:
        m = WanTransformer3DModel(**kwargs, layer_cutoff=None)   # modified code
    except TypeError:
        m = WanTransformer3DModel(**kwargs)                      # original code (no layer_cutoff)
    return m


def make_input(B=1, C=48, F=4, H=8, W=8, A_dim=30, chunk_size=2, window_size=16):
    g = torch.Generator().manual_seed(SEED)
    def rnd(*s):
        return torch.randn(*s, generator=g)
    # latent (video) dict
    noisy_lat = rnd(B, C, F, H, W)
    lat = rnd(B, C, F, H, W)
    lat_grid = get_mesh_id(F, H // 2, W // 2, t=0, action=False)[None].repeat(B, 1, 1)
    ts = torch.randint(0, 1000, (B, F), generator=g).float()
    cts = torch.zeros(B, F)
    text_emb = rnd(B, 512, 64)
    latent_dict = dict(noisy_latents=noisy_lat, latent=lat, grid_id=lat_grid,
                       timesteps=ts, cond_timesteps=cts, text_emb=text_emb)
    # action dict
    noisy_act = rnd(B, A_dim, F, 1, 1)
    act = rnd(B, A_dim, F, 1, 1)
    act_grid = get_mesh_id(F, 1, 1, t=1, action=True)[None].repeat(B, 1, 1)
    a_ts = torch.randint(0, 1000, (B, F), generator=g).float()
    a_cts = torch.zeros(B, F)
    action_dict = dict(noisy_latents=noisy_act, latent=act, grid_id=act_grid,
                       timesteps=a_ts, cond_timesteps=a_cts, text_emb=text_emb,
                       actions_mask=torch.ones(B, A_dim, F, 1, 1).bool())
    return dict(latent_dict=latent_dict, action_dict=action_dict,
                chunk_size=chunk_size, window_size=window_size)


def to_dev(d):
    # float tensors -> bfloat16 (model is bf16); keep int/bool/timesteps as-is for embedders
    keep = {"actions_mask"}
    for k, v in d.items():
        if torch.is_tensor(v):
            if v.is_floating_point() and k not in keep:
                v = v.to(torch.bfloat16)
            d[k] = v.to(DEV)
        elif isinstance(v, dict):
            to_dev(v)
    return d


def run():
    torch.manual_seed(SEED)
    model = build_model().to(DEV).to(torch.bfloat16).eval()
    inp = to_dev(make_input())
    with torch.no_grad():
        lat_out, act_out = model(inp, train_mode=True)
    out = {"lat": lat_out.float().cpu(), "act": act_out.float().cpu()}
    path = os.path.join(os.environ.get("OUT_DIR", "/tmp"), f"layercut_out_{TAG}.pt")
    torch.save(out, path)
    print(f"[{TAG}] saved {path}  lat{tuple(lat_out.shape)} act{tuple(act_out.shape)}")
    print(f"  lat.sum={lat_out.float().sum().item():.6f}  act.sum={act_out.float().sum().item():.6f}")


def compare():
    out = os.environ.get("OUT_DIR", "/tmp")
    a = torch.load(os.path.join(out, "layercut_out_modified.pt"))
    b = torch.load(os.path.join(out, "layercut_out_original.pt"))
    for k in ("lat", "act"):
        d = (a[k] - b[k]).abs().max().item()
        print(f"  {k}: max_diff = {d:.3e}  {'OK (bit-exact)' if d == 0.0 else 'DIFF!'}")
    md = max((a[k] - b[k]).abs().max().item() for k in ("lat", "act"))
    print("\nRESULT:", "BIT-EXACT no-op PASSED" if md == 0.0 else f"FAILED max_diff={md:.3e}")
    sys.exit(0 if md == 0.0 else 1)


if TAG == "compare":
    compare()
else:
    run()
