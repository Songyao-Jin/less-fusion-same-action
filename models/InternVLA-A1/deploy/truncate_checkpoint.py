#!/usr/bin/env python
"""Write the deployment checkpoint of an InternVLA-A1 policy trained under early-layer fusion.

Under early-layer fusion with N layers, Und and Gen layers >= N are never read at action inference (see
QwenA1Config.backbone_num_layers). This script copies a checkpoint directory, drops those layers from
model.safetensors and sets `backbone_num_layers = N` in config.json, so the result loads as a shallower model with no
mask and no flags:

    python deploy/truncate_checkpoint.py <checkpoint_dir> <output_dir> --layers 14

The checkpoint's fusion record (QwenA1Config.fusion / fusion_layers / random_seed in config.json) must say early-layer
fusion with N = --layers; a checkpoint written before the record existed gets `fusion = early, fusion_layers = N`
written into the output, so every deployment checkpoint carries its pattern and is evaluated without flags.

Pure Python (no torch / safetensors needed): the safetensors header is rewritten and the kept tensors are copied byte
for byte. The output is checked by re-reading it. The full checkpoint stays the one to evaluate under the fusion mask
or to fine-tune further; the truncated one is inference only.
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import struct
import sys
from pathlib import Path

UND_LAYERS = "model.qwen3_vl_with_expert.und_expert.model.language_model.layers."
GEN_LAYERS = "model.qwen3_vl_with_expert.gen_expert.layers."
ACT_LAYERS = "model.qwen3_vl_with_expert.act_expert.layers."
_LAYER_RE = re.compile(r"\.layers\.(\d+)\.")

CHUNK = 64 << 20


def read_header(path: Path) -> tuple[dict, dict | None, int]:
    """(tensors, __metadata__, data section start) of a safetensors file."""
    with path.open("rb") as f:
        (n,) = struct.unpack("<Q", f.read(8))
        header = json.loads(f.read(n))
    metadata = header.pop("__metadata__", None)
    return header, metadata, 8 + n


def layer_index(key: str, prefix: str) -> int | None:
    if not key.startswith(prefix):
        return None
    return int(key[len(prefix):].split(".", 1)[0])


def depth(header: dict, prefix: str) -> int:
    idx = [layer_index(k, prefix) for k in header]
    idx = [i for i in idx if i is not None]
    return max(idx) + 1 if idx else 0


def plan(header: dict, layers: int) -> tuple[list[str], list[str]]:
    """(kept keys, dropped keys) in file order."""
    by_offset = sorted(header, key=lambda k: header[k]["data_offsets"][0])
    dropped = []
    kept = []
    for key in by_offset:
        i = layer_index(key, UND_LAYERS)
        if i is None:
            i = layer_index(key, GEN_LAYERS)
        (dropped if (i is not None and i >= layers) else kept).append(key)
    return kept, dropped


def write_truncated(src: Path, dst: Path, kept: list[str], header: dict, metadata: dict | None, data_start: int) -> int:
    new_header: dict = {}
    if metadata is not None:
        new_header["__metadata__"] = metadata
    offset = 0
    for key in kept:
        start, end = header[key]["data_offsets"]
        size = end - start
        new_header[key] = {"dtype": header[key]["dtype"], "shape": header[key]["shape"], "data_offsets": [offset, offset + size]}
        offset += size
    payload = json.dumps(new_header, separators=(",", ":")).encode("utf-8")
    payload += b" " * (-len(payload) % 8)   # safetensors pads the header to 8 bytes
    with src.open("rb") as fin, dst.open("wb") as fout:
        fout.write(struct.pack("<Q", len(payload)))
        fout.write(payload)
        for key in kept:
            start, end = header[key]["data_offsets"]
            fin.seek(data_start + start)
            left = end - start
            while left:
                buf = fin.read(min(CHUNK, left))
                if not buf:
                    raise IOError(f"unexpected end of {src} while copying {key}")
                fout.write(buf)
                left -= len(buf)
    return 8 + len(payload) + offset


def verify(dst: Path, expected_keys: list[str], src_header: dict, expected_size: int) -> None:
    header, _, data_start = read_header(dst)
    if set(header) != set(expected_keys):
        raise AssertionError("key set of the output differs from the plan")
    end = 0
    for key in sorted(header, key=lambda k: header[k]["data_offsets"][0]):
        s, e = header[key]["data_offsets"]
        if s != end:
            raise AssertionError(f"data offsets are not contiguous at {key}")
        if e - s != src_header[key]["data_offsets"][1] - src_header[key]["data_offsets"][0]:
            raise AssertionError(f"size of {key} changed")
        if header[key]["dtype"] != src_header[key]["dtype"] or header[key]["shape"] != src_header[key]["shape"]:
            raise AssertionError(f"dtype/shape of {key} changed")
        end = e
    if data_start + end != expected_size or dst.stat().st_size != expected_size:
        raise AssertionError(f"size mismatch: header says {data_start + end}, file is {dst.stat().st_size}, expected {expected_size}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("checkpoint_dir", type=Path, help="directory with model.safetensors and config.json (lerobot layout)")
    ap.add_argument("output_dir", type=Path)
    ap.add_argument("--layers", type=int, required=True, help="N: Und and Gen keep layers 0..N-1 (14 = early-half fusion)")
    ap.add_argument("--dry-run", action="store_true", help="print the plan and exit")
    args = ap.parse_args()

    src_dir, out_dir, layers = args.checkpoint_dir, args.output_dir, args.layers
    weights = src_dir / "model.safetensors"
    config_path = src_dir / "config.json"
    for p in (weights, config_path):
        if not p.exists():
            sys.exit(f"missing {p}")
    config = json.loads(config_path.read_text())
    if int(config.get("backbone_num_layers", 0) or 0) > 0:
        sys.exit(f"{config_path} already has backbone_num_layers={config['backbone_num_layers']}: start from the full checkpoint")
    recorded = config.get("fusion")
    if recorded is not None:
        rec_layers = int(config.get("fusion_layers", 14))
        if recorded != "early":
            sys.exit(f"{config_path} records fusion={recorded!r}: only a checkpoint trained under early-layer fusion can be truncated")
        if rec_layers != layers:
            sys.exit(f"{config_path} records early-layer fusion with N = {rec_layers}: --layers must be {rec_layers}")
        print(f"[meta] config.json records early-layer fusion with N = {rec_layers}")
    else:
        print(f"[meta] config.json has no fusion record (written before the fields existed): recording fusion=early fusion_layers={layers}")

    header, metadata, data_start = read_header(weights)
    depths = {"und": depth(header, UND_LAYERS), "gen": depth(header, GEN_LAYERS), "act": depth(header, ACT_LAYERS)}
    if min(depths.values()) == 0:
        sys.exit(f"not an InternVLA-A1 checkpoint: expert depths {depths}")
    if not 1 <= layers < depths["und"] or depths["und"] != depths["gen"]:
        sys.exit(f"--layers must be in [1, {depths['und'] - 1}] for expert depths {depths}")

    kept, dropped = plan(header, layers)
    size = lambda keys: sum(header[k]["data_offsets"][1] - header[k]["data_offsets"][0] for k in keys)
    print(f"[plan] expert depths {depths} -> Und/Gen {layers}, Act {depths['act']}")
    print(f"[plan] keep {len(kept)} tensors ({size(kept) / 2**30:.2f} GiB), drop {len(dropped)} tensors "
          f"({size(dropped) / 2**30:.2f} GiB): Und/Gen layers {layers}..{depths['und'] - 1}")
    if args.dry_run:
        return

    if out_dir.exists() and not out_dir.is_dir():
        sys.exit(f"{out_dir} exists and is not a directory")
    if out_dir.exists() and any(out_dir.iterdir()):
        sys.exit(f"{out_dir} exists and is not empty")
    out_dir.mkdir(parents=True, exist_ok=True)
    # Evaluation needs model.safetensors, config.json and stats.json. train_config.json is the training run's own
    # record (local dataset and output paths) and the optimizer / training state of a lerobot checkpoint live next
    # to pretrained_model/, so neither ends up in the deployment checkpoint.
    for entry in sorted(src_dir.iterdir()):
        if entry.name in ("model.safetensors", "config.json") or entry.resolve() == out_dir.resolve():
            continue
        if entry.name == "train_config.json" or entry.suffix in (".safetensors", ".pt", ".pth", ".bin", ".ckpt"):
            print(f"[copy] skipping {entry.name} (not part of the deployment checkpoint)")
            continue
        if entry.is_dir():
            shutil.copytree(entry, out_dir / entry.name, symlinks=True)
        else:
            shutil.copy2(entry, out_dir / entry.name)
        print(f"[copy] {entry.name}")
    config.update({"backbone_num_layers": layers, "fusion": "early", "fusion_layers": layers})
    config.setdefault("random_seed", 42)
    (out_dir / "config.json").write_text(json.dumps(config, indent=4) + "\n")

    out_weights = out_dir / "model.safetensors"
    expected = write_truncated(weights, out_weights, kept, header, metadata, data_start)
    verify(out_weights, kept, header, expected)
    print(f"[done] {out_weights} ({expected / 2**30:.2f} GiB, {len(kept)} tensors); "
          f"config.json: backbone_num_layers={layers} fusion=early fusion_layers={layers}")
    print("[done] evaluate it without fusion flags (--args.fusion auto reads config.json); early with fusion_layers = N is the same thing")


if __name__ == "__main__":
    main()
