"""Checks for the fusion record a checkpoint carries (QwenA1Config.fusion / fusion_layers / random_seed in config.json;
CPU, run inside the training environment; no checkpoint needed, config.json files are written to a temp dir).

    python tests/test_fusion_metadata.py

  1. same_pattern: dense ignores both parameters, early compares fusion_layers, random compares the seed.
  2. resolve_eval_spec without a record: auto -> dense (default); explicit flags honoured; a pre-record deployment
     checkpoint still accepts dense / early N and refuses random / another N.
  3. resolve_eval_spec with a record: auto -> the record; the same explicit pattern is accepted (the record is returned);
     a different one is refused with both patterns in the message; a typo, or a record without the parameter its mode
     uses, is refused.
  4. Deployment checkpoints with a record (early N + backbone_num_layers N): auto -> early N; dense and random refused;
     a dense or random record on a truncated checkpoint is refused.
  5. QwenA1Config: the record is validated (also against backbone_num_layers) and survives a save / load round trip;
     a config.json without the fields loads with the defaults.
  6. apply_fusion_args of lerobot_train_with_fusion_mask.py: explicit flags win over an init record (new run), auto
     inherits it, --policy.fusion* overrides and stray --fusion_layers / --random_seed are refused, resume keeps the
     record and refuses a different explicit pattern or a record-less checkpoint under auto; an unreachable init record
     is refused under auto and ignored (warning) with an explicit --fusion.
  7. QwenA1Policy._check_fusion_record: a sparse record without the matching training mask is refused in forward.
"""
import argparse
import importlib.util
import json
import os
import sys
import tempfile
import types

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "src"))

from lerobot.configs.policies import PreTrainedConfig  # noqa: E402
from lerobot.policies.InternVLA_A1_3B.configuration_internvla_a1 import QwenA1Config  # noqa: E402
from lerobot.policies.InternVLA_A1_3B.fusion_mask import (  # noqa: E402
    FusionSpec, check_spec_for_checkpoint, fusion_fields_of, resolve_eval_spec, same_pattern,
)


def check(name, ok):
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}")
    return bool(ok)


def raises(fn, exc=ValueError, contains=()):
    try:
        fn()
    except exc as e:
        msg = str(e)
        return all(c in msg for c in contains) or print(f"        message lacks {contains}: {msg}") is not None and False
    return False


def write_config(d, record):
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, "config.json"), "w") as f:
        json.dump({"type": "qwena1", "chunk_size": 50, **record}, f)
    return d


def main():
    ok = True
    D, E14, E7, R42, R43 = (FusionSpec(), FusionSpec("early", 14), FusionSpec("early", 7), FusionSpec("random", 14, 42),
                            FusionSpec("random", 14, 43))

    print("1. same_pattern")
    ok &= check("dense == dense whatever the parameters", same_pattern(D, FusionSpec("dense", 7, 1)))
    ok &= check("early 14 == early 14 with another seed", same_pattern(E14, FusionSpec("early", 14, 7)))
    ok &= check("early 14 != early 7", not same_pattern(E14, E7))
    ok &= check("random 42 == random 42 with other layers", same_pattern(R42, FusionSpec("random", 3, 42)))
    ok &= check("random 42 != random 43", not same_pattern(R42, R43))
    ok &= check("early != random", not same_pattern(E14, R42))

    with tempfile.TemporaryDirectory() as tmp:
        print("2. resolve_eval_spec without a record")
        norec = write_config(os.path.join(tmp, "norec"), {})
        ok &= check("no record -> fusion_fields_of is None", fusion_fields_of(norec) is None)
        ok &= check("auto -> dense / default", resolve_eval_spec(None, norec) == (D, "default"))
        ok &= check("explicit early 14 honoured", resolve_eval_spec(E14, norec) == (E14, "flags"))
        ok &= check("missing config.json -> dense", resolve_eval_spec(None, os.path.join(tmp, "nothing")) == (D, "default"))
        legacy = write_config(os.path.join(tmp, "legacy_deploy"), {"backbone_num_layers": 14})
        ok &= check("pre-record deployment: auto -> dense", resolve_eval_spec(None, legacy)[0] == D)
        ok &= check("pre-record deployment: early 14 accepted", resolve_eval_spec(E14, legacy)[0] == E14)
        ok &= check("pre-record deployment: random refused", raises(lambda: resolve_eval_spec(R42, legacy)))
        ok &= check("pre-record deployment: early 7 refused", raises(lambda: resolve_eval_spec(E7, legacy)))

        print("3. resolve_eval_spec with a record")
        rec = write_config(os.path.join(tmp, "rec"), {"fusion": "early", "fusion_layers": 14, "random_seed": 42})
        ok &= check("auto -> the record", resolve_eval_spec(None, rec) == (E14, "checkpoint"))
        ok &= check("same explicit pattern accepted, record returned",
                    resolve_eval_spec(FusionSpec("early", 14, 7), rec) == (E14, "flags"))
        ok &= check("explicit dense refused", raises(lambda: resolve_eval_spec(D, rec), contains=("records", "early", "dense")))
        ok &= check("explicit random refused", raises(lambda: resolve_eval_spec(R42, rec)))
        ok &= check("explicit early 7 refused", raises(lambda: resolve_eval_spec(E7, rec)))
        recr = write_config(os.path.join(tmp, "rec_random"), {"fusion": "random", "random_seed": 7})
        ok &= check("random record -> random 7 (layers default)", resolve_eval_spec(None, recr) == (FusionSpec("random", 14, 7), "checkpoint"))
        typo = write_config(os.path.join(tmp, "typo"), {"fusion": "ealry"})
        ok &= check("typo in the record names the file", raises(lambda: resolve_eval_spec(None, typo), contains=("typo",)))
        part = write_config(os.path.join(tmp, "partial_early"), {"fusion": "early"})
        ok &= check("early record without fusion_layers refused (no silent default)", raises(lambda: resolve_eval_spec(None, part)))
        part_r = write_config(os.path.join(tmp, "partial_random"), {"fusion": "random", "random_seed": None})
        ok &= check("random record without random_seed refused", raises(lambda: resolve_eval_spec(None, part_r)))

        print("4. deployment checkpoints with a record")
        dep = write_config(os.path.join(tmp, "dep"), {"backbone_num_layers": 14, "fusion": "early", "fusion_layers": 14})
        ok &= check("auto -> early 14", resolve_eval_spec(None, dep) == (E14, "checkpoint"))
        ok &= check("early 14 accepted", resolve_eval_spec(E14, dep) == (E14, "flags"))
        ok &= check("dense refused (the record is the truth)", raises(lambda: resolve_eval_spec(D, dep)))
        ok &= check("random refused", raises(lambda: resolve_eval_spec(R42, dep)))
        badrec = write_config(os.path.join(tmp, "dep_bad"), {"backbone_num_layers": 14, "fusion": "random", "random_seed": 42})
        ok &= check("random record on a truncated checkpoint refused", raises(lambda: resolve_eval_spec(None, badrec)))
        dense_dep = write_config(os.path.join(tmp, "dep_dense"), {"backbone_num_layers": 14, "fusion": "dense", "fusion_layers": 14})
        ok &= check("dense record on a truncated checkpoint refused", raises(lambda: resolve_eval_spec(None, dense_dep), contains=("truncated",)))
        ok &= check("check_spec_for_checkpoint depth", check_spec_for_checkpoint(E14, dep) == 14)

        print("5. QwenA1Config validation and round trip")
        ok &= check("random + backbone 14 refused", raises(lambda: QwenA1Config(fusion="random", backbone_num_layers=14)))
        ok &= check("early 10 + backbone 14 refused", raises(lambda: QwenA1Config(fusion="early", fusion_layers=10, backbone_num_layers=14)))
        ok &= check("early 14 + backbone 14 ok", QwenA1Config(fusion="early", fusion_layers=14, backbone_num_layers=14).fusion == "early")
        ok &= check("backbone 14 with defaults (legacy) ok", QwenA1Config(backbone_num_layers=14).fusion == "dense")
        ok &= check("unknown mode refused", raises(lambda: QwenA1Config(fusion="layercut")))
        ok &= check("negative fusion_layers refused", raises(lambda: QwenA1Config(fusion_layers=-1)))
        c = QwenA1Config()
        c.fusion = "random"
        c.backbone_num_layers = 14
        ok &= check("validate_fusion after assignment refuses", raises(c.validate_fusion))
        save_dir = os.path.join(tmp, "roundtrip")
        os.makedirs(save_dir)
        QwenA1Config(fusion="early", fusion_layers=14, random_seed=5)._save_pretrained(__import__("pathlib").Path(save_dir))
        loaded = PreTrainedConfig.from_pretrained(save_dir)
        ok &= check("save / load keeps the record", (loaded.fusion, loaded.fusion_layers, loaded.random_seed) == ("early", 14, 5))
        ok &= check("raw file carries the keys", fusion_fields_of(save_dir) == FusionSpec("early", 14, 5))
        old = PreTrainedConfig.from_pretrained(norec)
        ok &= check("config.json without the fields loads with the defaults", (old.fusion, old.fusion_layers, old.random_seed) == ("dense", 14, 42))

        print("6. apply_fusion_args (trainer)")
        spec_mod = importlib.util.spec_from_file_location(
            "train_wrapper", os.path.join(ROOT, "src", "lerobot", "scripts", "lerobot_train_with_fusion_mask.py"))
        wrapper = importlib.util.module_from_spec(spec_mod)
        spec_mod.loader.exec_module(wrapper)
        logs = []
        log = logs.append

        def fa(fusion="auto", layers=None, seed=None):
            return argparse.Namespace(fusion=fusion, fusion_layers=layers, random_seed=seed)

        def cfg_with(pretrained_path=None, resume=False, **policy_kwargs):
            pol = QwenA1Config(**policy_kwargs)
            pol.pretrained_path = pretrained_path
            return types.SimpleNamespace(policy=pol, resume=resume)

        parsed = wrapper.parse_fusion_args(["--fusion", "early", "--fusion_layers", "7", "--steps", "10"])
        ok &= check("parse_fusion_args takes its flags and leaves the rest", (parsed.fusion, parsed.fusion_layers, parsed.random_seed) == ("early", 7, None))
        parsed = wrapper.parse_fusion_args(["--steps", "10"])
        ok &= check("parse_fusion_args default auto / None", (parsed.fusion, parsed.fusion_layers, parsed.random_seed) == ("auto", None, None))

        cfg = cfg_with(norec)
        s = wrapper.apply_fusion_args(cfg, fa("early"), log=log, argv=[])
        ok &= check("explicit early without layers -> 14, written into cfg.policy",
                    s == E14 and (cfg.policy.fusion, cfg.policy.fusion_layers, cfg.policy.random_seed) == ("early", 14, 42))
        cfg = cfg_with(norec)
        s = wrapper.apply_fusion_args(cfg, fa("dense", seed=7), log=log, argv=[])
        ok &= check("dense ignores --random_seed (noted), record dense/14/42", s == D and cfg.policy.random_seed == 42 and any("not used" in m for m in logs))
        cfg = cfg_with(recr)
        s = wrapper.apply_fusion_args(cfg, fa(), log=log, argv=[])
        ok &= check("auto inherits the init record (random 7)", s == FusionSpec("random", 14, 7) and cfg.policy.random_seed == 7)
        cfg = cfg_with(recr)
        s = wrapper.apply_fusion_args(cfg, fa("early", layers=14), log=log, argv=[])
        ok &= check("explicit early wins over the init's random record (new run), logged",
                    s == E14 and any("this run trains under" in m for m in logs))
        cfg = cfg_with(norec)
        s = wrapper.apply_fusion_args(cfg, fa(), log=log, argv=[])
        ok &= check("auto with a record-less init -> dense", s == D)
        cfg = cfg_with(None)
        s = wrapper.apply_fusion_args(cfg, fa("random", seed=3), log=log, argv=[])
        ok &= check("no init checkpoint: explicit random 3", s == FusionSpec("random", 14, 3))
        ok &= check("--policy.fusion override refused",
                    raises(lambda: wrapper.apply_fusion_args(cfg_with(norec), fa("early"), log=log, argv=["--policy.fusion=early"])))
        ok &= check("--fusion_layers under auto refused",
                    raises(lambda: wrapper.apply_fusion_args(cfg_with(norec), fa(layers=10), log=log, argv=[])))
        cfg = cfg_with(rec, resume=True)
        s = wrapper.apply_fusion_args(cfg, fa(), log=log, argv=[])
        ok &= check("resume + auto -> the record", s == E14)
        cfg = cfg_with(rec, resume=True)
        s = wrapper.apply_fusion_args(cfg, fa("early", layers=14), log=log, argv=[])
        ok &= check("resume + same explicit pattern ok", s == E14)
        ok &= check("resume + different explicit pattern refused",
                    raises(lambda: wrapper.apply_fusion_args(cfg_with(rec, resume=True), fa("random"), log=log, argv=[]), contains=("resume mismatch",)))
        ok &= check("resume of a record-less run under auto refused",
                    raises(lambda: wrapper.apply_fusion_args(cfg_with(norec, resume=True), fa(), log=log, argv=[]), contains=("no fusion record",)))
        cfg = cfg_with(norec, resume=True)
        s = wrapper.apply_fusion_args(cfg, fa("early"), log=log, argv=[])
        ok &= check("resume of a record-less run with explicit --fusion recorded from now on", s == E14 and cfg.policy.fusion == "early")
        ok &= check("auto with an unreadable init config.json refused (no silent dense)",
                    raises(lambda: wrapper.apply_fusion_args(cfg_with("/definitely/missing/init"), fa(), log=log, argv=[]),
                           contains=("needs the init checkpoint's record",)))
        cfg = cfg_with("/definitely/missing/init")
        s = wrapper.apply_fusion_args(cfg, fa("early"), log=log, argv=[])
        ok &= check("explicit --fusion with an unreadable init config.json proceeds (warning)", s == E14)
        ok &= check("non-qwena1 policy refused",
                    raises(lambda: wrapper.apply_fusion_args(types.SimpleNamespace(policy=object(), resume=False), fa(), log=log, argv=[])))

        print("7. QwenA1Policy._check_fusion_record")
        from lerobot.policies.InternVLA_A1_3B.modeling_internvla_a1 import QwenA1Policy
        stub = types.SimpleNamespace(config=QwenA1Config(fusion="early", fusion_layers=14))
        ok &= check("sparse record without a mask refused", raises(lambda: QwenA1Policy._check_fusion_record(stub), RuntimeError, ("no", "lerobot_train_with_fusion_mask")) or
                    raises(lambda: QwenA1Policy._check_fusion_record(stub), RuntimeError))
        stub._fusion_training_spec = FusionSpec("early", 7)
        ok &= check("sparse record with another mask refused", raises(lambda: QwenA1Policy._check_fusion_record(stub), RuntimeError))
        stub._fusion_training_spec = FusionSpec("early", 14, 99)
        QwenA1Policy._check_fusion_record(stub)
        ok &= check("matching mask passes", True)
        QwenA1Policy._check_fusion_record(types.SimpleNamespace(config=QwenA1Config()))
        ok &= check("dense record never checks", True)

    print("\nfusion_metadata", "PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
