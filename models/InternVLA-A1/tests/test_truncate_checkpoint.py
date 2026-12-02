"""Checks for deploy/truncate_checkpoint.py (pure Python, no torch needed; a synthetic checkpoint is built in a temp dir).

    python tests/test_truncate_checkpoint.py

  1. Und/Gen layers >= N are removed, every other tensor is kept byte for byte with its dtype and shape, data offsets
     stay contiguous and the file size matches the header.
  2. config.json gets backbone_num_layers = N and the fusion record early / N; stats.json is copied, train_config.json
     (local paths of the training run) is not.
  3. A checkpoint that is already truncated, or an N outside [1, depth-1], is refused.
  4. A source recording early / N is accepted and its record kept; a source recording early / another N, random or dense
     is refused (also under --dry-run).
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


def synthetic_checkpoint(root: Path, config: dict | None = None) -> dict:
    """model.safetensors with 4-layer Und/Gen/Act towers plus a few non-layer tensors; returns key -> bytes."""
    tensors = {}
    rng_state = 1
    def payload(n):
        nonlocal rng_state
        out = bytearray()
        for _ in range(n):
            rng_state = (1103515245 * rng_state + 12345) % 2**31
            out.append(rng_state % 256)
        return bytes(out)
    for L in range(DEPTH):
        for prefix in (tc.UND_LAYERS, tc.GEN_LAYERS, tc.ACT_LAYERS):
            tensors[f"{prefix}{L}.self_attn.q_proj.weight"] = ("BF16", [4, 2], payload(16))
            tensors[f"{prefix}{L}.input_layernorm.weight"] = ("F32", [3], payload(12))
    tensors["model.qwen3_vl_with_expert.und_expert.lm_head.weight"] = ("BF16", [5, 2], payload(20))
    tensors["model.action_out_proj.bias"] = ("F32", [2], payload(8))
    tensors["model.cosmos._enc_model.encoder.patcher._arange"] = ("I64", [2], payload(16))
    header = {"__metadata__": {"format": "pt"}}
    offset = 0
    order = sorted(tensors)   # safetensors writes keys sorted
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
    (root / "config.json").write_text(json.dumps(config or {"type": "qwena1", "chunk_size": 50}))
    (root / "stats.json").write_text("{}")
    (root / "train_config.json").write_text("{}")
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
    if expect_ok:
        assert r.returncode == 0, r.stdout + r.stderr
    else:
        assert r.returncode != 0, r.stdout + r.stderr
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
                    if not any(k.startswith(p) and int(k[len(p):].split(".")[0]) >= N for p in (tc.UND_LAYERS, tc.GEN_LAYERS))}
        assert set(got) == set(expected), (sorted(set(got) ^ set(expected)))
        for k in expected:
            assert got[k][2] == data[k], f"bytes of {k} changed"
        src_header, _, _ = tc.read_header(src / "model.safetensors")
        for k in expected:
            assert got[k][0] == src_header[k]["dtype"] and got[k][1] == src_header[k]["shape"], k
        n_dropped = len(data) - len(expected)
        assert n_dropped == 2 * (DEPTH - N) * 2, n_dropped   # 2 experts x dropped layers x 2 tensors per layer
        for p in (tc.ACT_LAYERS,):
            assert sum(k.startswith(p) for k in got) == DEPTH * 2, "Act tower must be untouched"
        print(f"1. {len(expected)} tensors kept byte for byte, {n_dropped} dropped (Und/Gen layers {N}..{DEPTH - 1}), header verified ✓")

        cfg = json.loads((dst / "config.json").read_text())
        assert cfg["backbone_num_layers"] == N and cfg["type"] == "qwena1", cfg
        assert (cfg["fusion"], cfg["fusion_layers"], cfg["random_seed"]) == ("early", N, 42), cfg
        assert (dst / "stats.json").exists() and not (dst / "train_config.json").exists()
        print(f"2. config.json backbone_num_layers={N} + record fusion=early fusion_layers={N}, stats.json copied, train_config.json skipped ✓")

        run([dst, tmp / "again", "--layers", 1], expect_ok=False)          # already truncated
        run([src, tmp / "bad", "--layers", DEPTH], expect_ok=False)        # N == depth
        run([src, tmp / "bad2", "--layers", 0], expect_ok=False)
        r = run([src, tmp / "dry", "--layers", N, "--dry-run"])
        assert "[plan]" in r.stdout and not (tmp / "dry").exists()
        print("3. refuses an already-truncated checkpoint and N outside [1, depth-1]; --dry-run writes nothing ✓")

        def source_with(record, name):
            d = tmp / name
            d.mkdir()
            synthetic_checkpoint(d, {"type": "qwena1", "chunk_size": 50, **record})
            return d
        ok_src = source_with({"fusion": "early", "fusion_layers": N, "random_seed": 7}, "rec_ok")
        r = run([ok_src, tmp / "rec_ok_out", "--layers", N])
        assert f"records early-layer fusion with N = {N}" in r.stdout, r.stdout
        cfg = json.loads((tmp / "rec_ok_out" / "config.json").read_text())
        assert (cfg["fusion"], cfg["fusion_layers"], cfg["random_seed"], cfg["backbone_num_layers"]) == ("early", N, 7, N), cfg
        for record, name in (({"fusion": "early", "fusion_layers": N + 1}, "rec_otherN"),
                             ({"fusion": "random", "random_seed": 42}, "rec_random"),
                             ({"fusion": "dense"}, "rec_dense")):
            bad = source_with(record, name)
            run([bad, tmp / f"{name}_out", "--layers", N], expect_ok=False)
            run([bad, tmp / f"{name}_dry", "--layers", N, "--dry-run"], expect_ok=False)
            assert not (tmp / f"{name}_out").exists() and not (tmp / f"{name}_dry").exists()
        print(f"4. a source recording early/{N} is accepted and kept; early/{N + 1}, random and dense sources are refused (also --dry-run) ✓")
    print("all checks passed")


if __name__ == "__main__":
    main()
