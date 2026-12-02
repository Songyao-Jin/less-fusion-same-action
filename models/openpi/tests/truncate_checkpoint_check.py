"""Checks for deploy/truncate_checkpoint.py (pure Python, no torch needed; a synthetic checkpoint is built in a temp dir).

    python tests/truncate_checkpoint_check.py

  1. PaliGemma text layers >= N are removed, every other tensor (expert, SigLIP, projections) is kept byte for byte
     with its dtype and shape, data offsets stay contiguous and the file size matches the header.
  2. structural_prune.json carries prefix_num_layers = N and fusion.json records early / N (num_layers = the expert
     depth); assets/ is copied; other *.safetensors files, optimizer.pt and metadata.pt are not.
  3. An already-truncated directory and an N outside [1, depth-1] are refused.
  4. A source whose fusion.json records early / N is accepted and the file carried over unchanged; a source recording
     early / another N, random or dense is refused and nothing is written.
"""
import json
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
SCRIPT = HERE.parent / "deploy" / "truncate_checkpoint.py"
sys.path.insert(0, str(SCRIPT.parent))
import truncate_checkpoint as tc  # noqa: E402

DEPTH = 4


def synthetic_checkpoint(root: Path) -> dict:
    tensors = {}
    state = 7
    def payload(n):
        nonlocal state
        out = bytearray()
        for _ in range(n):
            state = (1103515245 * state + 12345) % 2**31
            out.append(state % 256)
        return bytes(out)
    for L in range(DEPTH):
        tensors[f"{tc.PREFIX_LAYERS}{L}.self_attn.q_proj.weight"] = ("F32", [4, 2], payload(32))
        tensors[f"{tc.PREFIX_LAYERS}{L}.input_layernorm.weight"] = ("F32", [3], payload(12))
        tensors[f"{tc.EXPERT_LAYERS}{L}.self_attn.q_proj.weight"] = ("F32", [4, 2], payload(32))
        tensors[f"{tc.EXPERT_LAYERS}{L}.input_layernorm.dense.weight"] = ("F32", [3, 2], payload(24))
    tensors["paligemma_with_expert.paligemma.model.vision_tower.vision_model.encoder.layers.0.mlp.fc1.weight"] = ("F32", [2, 2], payload(16))
    tensors["paligemma_with_expert.paligemma.model.language_model.norm.weight"] = ("F32", [3], payload(12))
    tensors["action_out_proj.bias"] = ("F32", [2], payload(8))
    header = {"__metadata__": {"format": "pt"}}
    offset = 0
    order = sorted(tensors)
    for k in order:
        dtype, shape, data = tensors[k]
        header[k] = {"dtype": dtype, "shape": shape, "data_offsets": [offset, offset + len(data)]}
        offset += len(data)
    hb = json.dumps(header, separators=(",", ":")).encode()
    hb += b" " * (-len(hb) % 8)
    with (root / "model.safetensors").open("wb") as f:
        f.write(struct.pack("<Q", len(hb)))
        f.write(hb)
        for k in order:
            f.write(tensors[k][2])
    (root / "assets").mkdir()
    (root / "assets" / "norm_stats.json").write_text("{}")
    (root / "model_raw.safetensors").write_bytes(b"\x08" + b"\x00" * 7 + b"{}      ")
    (root / "optimizer.pt").write_bytes(b"\x00" * 16)
    (root / "metadata.pt").write_bytes(b"\x00" * 16)
    return {k: v[2] for k, v in tensors.items()}


def read_all(path: Path) -> dict:
    header, _, start = tc.read_header(path)
    out = {}
    with path.open("rb") as f:
        for k, v in header.items():
            s, e = v["data_offsets"]
            f.seek(start + s)
            out[k] = (v["dtype"], v["shape"], f.read(e - s))
    return out


def run(args, expect_ok=True):
    r = subprocess.run([sys.executable, str(SCRIPT), *map(str, args)], capture_output=True, text=True)
    assert (r.returncode == 0) == expect_ok, r.stdout + r.stderr
    return r


def main():
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        src, dst = tmp / "full", tmp / "trunc"
        src.mkdir()
        data = synthetic_checkpoint(src)
        N = 2
        run([src, dst, "--layers", N])

        got = read_all(dst / "model.safetensors")
        expected = {k: v for k, v in data.items()
                    if not (k.startswith(tc.PREFIX_LAYERS) and int(k[len(tc.PREFIX_LAYERS):].split(".")[0]) >= N)}
        assert set(got) == set(expected), sorted(set(got) ^ set(expected))
        src_header, _, _ = tc.read_header(src / "model.safetensors")
        for k in expected:
            assert got[k][2] == data[k], f"bytes of {k} changed"
            assert got[k][0] == src_header[k]["dtype"] and got[k][1] == src_header[k]["shape"], k
        assert sum(k.startswith(tc.EXPERT_LAYERS) for k in got) == DEPTH * 2, "expert tower must be untouched"
        print(f"1. {len(expected)} tensors kept byte for byte, {len(data) - len(expected)} dropped (text layers {N}..{DEPTH - 1}), header verified ✓")

        marker = json.loads((dst / tc.MARKER).read_text())
        assert marker["prefix_num_layers"] == N, marker
        fusion = json.loads((dst / tc.FUSION_JSON).read_text())
        assert (fusion["fusion"], fusion["fusion_layers"], fusion["random_seed"], fusion["num_layers"]) == ("early", N, None, DEPTH), fusion
        assert fusion["format"] == "less-fusion/fusion-v1", fusion
        assert (dst / "assets" / "norm_stats.json").exists() and not (dst / "model_raw.safetensors").exists()
        assert not (dst / "optimizer.pt").exists() and not (dst / "metadata.pt").exists()
        print(f"2. {tc.MARKER} prefix_num_layers={N}; {tc.FUSION_JSON} early/{N}; assets/ copied; model_raw.safetensors / optimizer.pt / metadata.pt skipped ✓")

        run([dst, tmp / "again", "--layers", 1], expect_ok=False)
        run([src, tmp / "bad", "--layers", DEPTH], expect_ok=False)
        run([src, tmp / "bad2", "--layers", 0], expect_ok=False)
        r = run([src, tmp / "dry", "--layers", N, "--dry-run"])
        assert "[plan]" in r.stdout and not (tmp / "dry").exists()
        print("3. refuses an already-truncated directory and N outside [1, depth-1]; --dry-run writes nothing ✓")

        def source_with(record, name):
            d = tmp / name
            d.mkdir()
            synthetic_checkpoint(d)
            (d / tc.FUSION_JSON).write_text(json.dumps(record, indent=2) + "\n")
            return d
        ok_src = source_with({"fusion": "early", "fusion_layers": N, "random_seed": None, "num_layers": DEPTH,
                              "format": "less-fusion/fusion-v1", "note": "test"}, "rec_ok")
        r = run([ok_src, tmp / "rec_ok_out", "--layers", N])
        assert f"records early-layer fusion with N = {N}" in r.stdout, r.stdout
        assert (tmp / "rec_ok_out" / tc.FUSION_JSON).read_bytes() == (ok_src / tc.FUSION_JSON).read_bytes()
        for record, name in (({"fusion": "early", "fusion_layers": N + 1}, "rec_otherN"),
                             ({"fusion": "random", "random_seed": 42}, "rec_random"),
                             ({"fusion": "dense"}, "rec_dense"),
                             ({"fusion": "early", "fusion_layers": None}, "rec_partial"),
                             ([N], "rec_not_object")):
            bad = source_with(record, name)
            run([bad, tmp / f"{name}_out", "--layers", N], expect_ok=False)
            run([bad, tmp / f"{name}_dry", "--layers", N, "--dry-run"], expect_ok=False)
            assert not (tmp / f"{name}_out").exists() and not (tmp / f"{name}_dry").exists()
        print(f"4. a source recording early/{N} is accepted and its {tc.FUSION_JSON} carried over; early/{N + 1}, random and dense sources are refused ✓")
    print("all checks passed")


if __name__ == "__main__":
    main()
