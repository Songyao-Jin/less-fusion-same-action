#!/usr/bin/env python
"""Write the deployment checkpoint of a pi0.5 (PyTorch) policy trained under early-layer fusion.

Under early-layer fusion with N layers, the PaliGemma text layers >= N are never read at inference (see
Pi0Config.prefix_num_layers). This script copies a PyTorch checkpoint directory, drops those layers from
model.safetensors and writes structural_prune.json = {"prefix_num_layers": N} next to it, so
policy_config.create_trained_policy (and therefore scripts/serve_policy.py) builds the shallower model with no fusion
variables:

    python deploy/truncate_checkpoint.py <checkpoint_dir> <output_dir> --layers 9

The checkpoint's fusion record (fusion.json, written by scripts/train_pytorch.py) must say early-layer fusion with
N = --layers and is carried over; a checkpoint written before the record existed gets a fusion.json recording early / N,
so every deployment checkpoint carries its pattern.

Pure Python (no torch / safetensors needed): the safetensors header is rewritten and the kept tensors are copied byte
for byte. The output is checked by re-reading it. The full checkpoint stays the one to serve under the fusion mask
or to fine-tune further; the truncated one is inference only.
"""
from __future__ import annotations

import argparse
import json
import shutil
import struct
import sys
from pathlib import Path

PREFIX_LAYERS = "paligemma_with_expert.paligemma.model.language_model.layers."
EXPERT_LAYERS = "paligemma_with_expert.gemma_expert.model.layers."
MARKER = "structural_prune.json"
FUSION_JSON = "fusion.json"   # the checkpoint's fusion record (openpi.models_pytorch.fusion_mask); kept torch-free here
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
    idx = [i for i in (layer_index(k, prefix) for k in header) if i is not None]
    return max(idx) + 1 if idx else 0


def plan(header: dict, layers: int) -> tuple[list[str], list[str]]:
    """(kept keys, dropped keys) in file order."""
    by_offset = sorted(header, key=lambda k: header[k]["data_offsets"][0])
    kept, dropped = [], []
    for key in by_offset:
        i = layer_index(key, PREFIX_LAYERS)
        (dropped if (i is not None and i >= layers) else kept).append(key)
    return kept, dropped


def write_truncated(src: Path, dst: Path, kept: list[str], header: dict, metadata: dict | None, data_start: int) -> int:
    new_header: dict = {}
    if metadata is not None:
        new_header["__metadata__"] = metadata
    offset = 0
    for key in kept:
        start, end = header[key]["data_offsets"]
        new_header[key] = {"dtype": header[key]["dtype"], "shape": header[key]["shape"], "data_offsets": [offset, offset + end - start]}
        offset += end - start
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
    ap.add_argument("checkpoint_dir", type=Path, help="PyTorch checkpoint directory with model.safetensors (+ assets/)")
    ap.add_argument("output_dir", type=Path)
    ap.add_argument("--layers", type=int, required=True, help="N: the PaliGemma text stack keeps layers 0..N-1 (9 = early-half fusion)")
    ap.add_argument("--dry-run", action="store_true", help="print the plan and exit")
    args = ap.parse_args()

    src_dir, out_dir, layers = args.checkpoint_dir, args.output_dir, args.layers
    weights = src_dir / "model.safetensors"
    if not weights.exists():
        sys.exit(f"missing {weights}")
    if (src_dir / MARKER).exists():
        sys.exit(f"{src_dir / MARKER} exists: start from the full checkpoint")
    src_fusion = None
    if (src_dir / FUSION_JSON).exists():
        try:
            src_fusion = json.loads((src_dir / FUSION_JSON).read_text())
        except ValueError as e:
            sys.exit(f"malformed {src_dir / FUSION_JSON}: {e}")
        if not isinstance(src_fusion, dict):
            sys.exit(f"malformed {src_dir / FUSION_JSON}: expected a JSON object")
    if src_fusion is not None:
        rec_mode, rec_layers = str(src_fusion.get("fusion", "")).strip().lower(), src_fusion.get("fusion_layers")
        if rec_mode != "early":
            sys.exit(f"{src_dir / FUSION_JSON} records fusion={rec_mode!r}: only a checkpoint trained under early-layer fusion can be truncated")
        if not isinstance(rec_layers, int) or rec_layers != layers:
            sys.exit(f"{src_dir / FUSION_JSON} records early-layer fusion with fusion_layers={rec_layers!r}: --layers must equal it")
        print(f"[meta] {FUSION_JSON} records early-layer fusion with N = {rec_layers}")
    else:
        print(f"[meta] no {FUSION_JSON} (checkpoint written before the record existed): recording early-layer fusion with N = {layers}")

    header, metadata, data_start = read_header(weights)
    depths = {"prefix": depth(header, PREFIX_LAYERS), "expert": depth(header, EXPERT_LAYERS)}
    if min(depths.values()) == 0:
        sys.exit(f"not a pi0 / pi0.5 PyTorch checkpoint: depths {depths}")
    if not 1 <= layers < depths["prefix"]:
        sys.exit(f"--layers must be in [1, {depths['prefix'] - 1}] for depths {depths}")

    kept, dropped = plan(header, layers)
    size = lambda keys: sum(header[k]["data_offsets"][1] - header[k]["data_offsets"][0] for k in keys)
    print(f"[plan] depths {depths} -> prefix {layers}, expert {depths['expert']}")
    print(f"[plan] keep {len(kept)} tensors ({size(kept) / 2**30:.2f} GiB), drop {len(dropped)} tensors "
          f"({size(dropped) / 2**30:.2f} GiB): PaliGemma text layers {layers}..{depths['prefix'] - 1}")
    if args.dry_run:
        return

    if out_dir.exists() and not out_dir.is_dir():
        sys.exit(f"{out_dir} exists and is not a directory")
    if out_dir.exists() and any(out_dir.iterdir()):
        sys.exit(f"{out_dir} exists and is not empty")
    out_dir.mkdir(parents=True, exist_ok=True)
    # Serving needs model.safetensors and assets/ (normalization statistics). A training step directory also holds
    # optimizer.pt (tens of GB) and metadata.pt (the training config with local paths); neither belongs in a
    # deployment checkpoint, nor does a second *.safetensors file (e.g. the raw weights next to an EMA copy).
    for entry in sorted(src_dir.iterdir()):
        if entry.name == "model.safetensors" or entry.resolve() == out_dir.resolve():
            continue
        if entry.name == "assets" and entry.is_dir():
            shutil.copytree(entry, out_dir / entry.name, symlinks=True)
            print("[copy] assets/")
        elif entry.is_file() and entry.suffix not in (".safetensors", ".pt", ".pth", ".bin", ".ckpt"):
            shutil.copy2(entry, out_dir / entry.name)
            print(f"[copy] {entry.name}")
        else:
            print(f"[copy] skipping {entry.name} (not part of the deployment checkpoint)")

    out_weights = out_dir / "model.safetensors"
    expected = write_truncated(weights, out_weights, kept, header, metadata, data_start)
    verify(out_weights, kept, header, expected)
    (out_dir / MARKER).write_text(json.dumps({
        "prefix_num_layers": layers,
        "dropped_tensors": len(dropped),
        "source": src_dir.resolve().name,
        "note": "PaliGemma text layers >= prefix_num_layers removed; built by deploy/truncate_checkpoint.py",
    }, indent=2) + "\n")
    if src_fusion is None:   # the copy loop above carried an existing record over unchanged
        (out_dir / FUSION_JSON).write_text(json.dumps({
            "fusion": "early",
            "fusion_layers": layers,
            "random_seed": None,
            "num_layers": depths["expert"],
            "format": "less-fusion/fusion-v1",
            "note": "early-layer fusion built into the model (PaliGemma text layers >= N removed); written by deploy/truncate_checkpoint.py",
        }, indent=2) + "\n")
    print(f"[done] {out_weights} ({expected / 2**30:.2f} GiB, {len(kept)} tensors); {MARKER}: prefix_num_layers={layers}; "
          f"{FUSION_JSON}: early / {layers}")
    print("[done] serve it without PI05_FUSION*: the fusion is built into the model and recorded in fusion.json")


if __name__ == "__main__":
    main()
