"""Checks for the fusion record a PyTorch checkpoint carries (fusion.json next to model.safetensors; CPU, torch needed,
no checkpoint: files are written to a temp dir).

    python tests/fusion_metadata_check.py

  1. same_pattern: dense ignores layers and seed, early compares the layers, random the seed; num_layers always.
  2. write_fusion_json / read_fusion_json round trip (null for the unused parameter); a malformed file, or a record
     without the parameter its mode uses, -> ValueError (never a silent default).
  3. resolve_checkpoint_spec: no file -> the environment / defaults; a record -> used when no PI05_FUSION* variable is
     set, checked against the variables actually set when any is (a different pattern -> ValueError, also for a lone
     PI05_RANDOM_SEED / PI05_FUSION_LAYERS); a caller-pinned spec wins; a previous checkpoint's record does not leak.
  4. resolve_train_spec: a resumed record is authoritative (explicit mismatch -> ValueError); explicit variables win over
     the init's record, the parameters not set come from it; the init's record is inherited; dense otherwise.
  5. The file written by deploy/truncate_checkpoint.py (its own torch-free writer) reads back as early / N.
  6. check_prefix_against_spec: a truncated build needs an early / N record; patterns from the variables are left to
     PI0Pytorch.
"""
import contextlib
import json
import os
import pathlib
import subprocess
import sys
import tempfile

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))
os.environ.setdefault("TORCHDYNAMO_DISABLE", "1")

from openpi.models_pytorch import fusion_mask as fm  # noqa: E402
from openpi.models_pytorch.fusion_mask import FusionSpec  # noqa: E402

ENV = ("PI05_FUSION", "PI05_FUSION_LAYERS", "PI05_RANDOM_SEED", "PI05_NUM_LAYERS")


@contextlib.contextmanager
def env(**kw):
    saved = {k: os.environ.pop(k) for k in ENV if k in os.environ}
    os.environ.update({k: str(v) for k, v in kw.items()})
    fm.set_spec(None)
    try:
        yield
    finally:
        for k in ENV:
            os.environ.pop(k, None)
        os.environ.update(saved)
        fm.set_spec(None)


def raises(fn, exc=ValueError, contains=()):
    try:
        fn()
    except exc as e:
        return all(c in str(e) for c in contains)
    return False


def main():
    D, E9, E6, R42, R7 = FusionSpec(), FusionSpec("early", 9), FusionSpec("early", 6), FusionSpec("random", 9, 42), FusionSpec("random", 9, 7)

    assert fm.same_pattern(D, FusionSpec("dense", 3, 1)) and fm.same_pattern(E9, FusionSpec("early", 9, 7))
    assert not fm.same_pattern(E9, E6) and fm.same_pattern(R42, FusionSpec("random", 2, 42)) and not fm.same_pattern(R42, R7)
    assert not fm.same_pattern(E9, R42) and not fm.same_pattern(D, FusionSpec("dense", num_layers=17))
    print("1. same_pattern: mode + num_layers, early -> layers, random -> seed, dense ignores both ✓")

    with tempfile.TemporaryDirectory() as tmp:
        tmp = pathlib.Path(tmp)
        for spec in (D, E9, R7):
            d = tmp / f"rt_{spec.mode}"
            d.mkdir()
            fm.write_fusion_json(d, spec, note="test")
            raw = json.loads((d / fm.FUSION_JSON).read_text())
            assert raw["format"] == fm.FUSION_FORMAT and raw["num_layers"] == 18
            assert (raw["fusion_layers"] is None) == (spec.mode != "early") and (raw["random_seed"] is None) == (spec.mode != "random"), raw
            back = fm.read_fusion_json(d)
            assert fm.same_pattern(back, spec), (back, spec)
        assert fm.read_fusion_json(tmp / "nothing") is None
        bad = tmp / "bad"
        bad.mkdir()
        (bad / fm.FUSION_JSON).write_text(json.dumps({"fusion": "ealry", "fusion_layers": 9}))
        assert raises(lambda: fm.read_fusion_json(bad), contains=("ealry",))
        for name, content in (("partial_random", '{"fusion": "random"}'), ("partial_early", '{"fusion": "early", "fusion_layers": null}'),
                              ("not_object", "[1, 2]"), ("bad_json", "{")):
            d = tmp / name
            d.mkdir()
            (d / fm.FUSION_JSON).write_text(content)
            assert raises(lambda: fm.read_fusion_json(d), contains=("malformed",)), name
        small = tmp / "small"
        small.mkdir()
        (small / fm.FUSION_JSON).write_text(json.dumps({"fusion": "dense", "num_layers": 4}))
        assert fm.read_fusion_json(small) == FusionSpec("dense", 4, 42, 4)
        print("2. fusion.json round trip for dense / early / random (unused parameter null); malformed or partial records refused ✓")

        norec, rec9, rec6, recr7 = tmp / "norec", tmp / "rec9", tmp / "rec6", tmp / "recr7"
        for d, spec in ((norec, None), (rec9, E9), (rec6, E6), (recr7, R7)):
            d.mkdir()
            if spec is not None:
                fm.write_fusion_json(d, spec)
        with env():
            assert fm.resolve_checkpoint_spec(norec) == (D, "env") and fm.spec_source() == "env"
        with env(PI05_FUSION="early", PI05_FUSION_LAYERS="6"):
            assert fm.resolve_checkpoint_spec(norec) == (E6, "env")          # no record: the variables, as before
        with env():
            spec, src = fm.resolve_checkpoint_spec(rec9)
            assert spec == E9 and src == "checkpoint" and fm.get_spec() == E9 and fm.spec_source() == "checkpoint"
            spec, src = fm.resolve_checkpoint_spec(norec)                     # next checkpoint without a record
            assert spec == D and src == "env" and fm.spec_source() == "env", (spec, src, fm.spec_source())
        with env(PI05_FUSION="early", PI05_FUSION_LAYERS="9"):
            assert fm.resolve_checkpoint_spec(rec9) == (E9, "checkpoint")
        with env(PI05_FUSION="early"):                                       # layers not set: taken from the record
            assert fm.resolve_checkpoint_spec(rec6) == (E6, "checkpoint")
        with env(PI05_FUSION="random", PI05_RANDOM_SEED="7"):
            assert fm.resolve_checkpoint_spec(recr7) == (R7, "checkpoint")
        with env(PI05_FUSION="dense"):
            assert raises(lambda: fm.resolve_checkpoint_spec(rec9), contains=("records", "unset PI05_FUSION*"))
        with env(PI05_FUSION="early", PI05_FUSION_LAYERS="6"):
            assert raises(lambda: fm.resolve_checkpoint_spec(rec9))
        with env(PI05_FUSION="random", PI05_RANDOM_SEED="42"):
            assert raises(lambda: fm.resolve_checkpoint_spec(recr7))
        with env(PI05_FUSION="early", PI05_FUSION_LAYERS="9", PI05_NUM_LAYERS="17"):
            assert raises(lambda: fm.resolve_checkpoint_spec(rec9))          # another depth is another pattern
        with env(PI05_RANDOM_SEED="42"):
            assert raises(lambda: fm.resolve_checkpoint_spec(recr7))         # a lone seed is checked against a random record
        with env(PI05_RANDOM_SEED="42"):
            assert fm.resolve_checkpoint_spec(rec9) == (E9, "checkpoint")     # ... and ignored by an early one (not used)
        with env(PI05_FUSION_LAYERS="6"):
            assert raises(lambda: fm.resolve_checkpoint_spec(rec9))
        with env():
            fm.set_spec(D)                                                    # deploy/bench.py gate A: dense pinned on an early checkpoint
            assert fm.resolve_checkpoint_spec(rec9) == (D, "caller") and fm.get_spec() == D
        print("3. resolve_checkpoint_spec: env without a record, record by default, variables checked, caller pin wins, no leak ✓")

        run_dir = tmp / "run" / "100"
        run_dir.mkdir(parents=True)
        fm.write_fusion_json(run_dir, E9)
        with env():
            assert fm.resolve_train_spec(resume_dir=run_dir, init_dir=norec)[0] == E9
        with env(PI05_FUSION="early", PI05_FUSION_LAYERS="9"):
            assert fm.resolve_train_spec(resume_dir=run_dir)[0] == E9
        with env(PI05_FUSION="random"):
            assert raises(lambda: fm.resolve_train_spec(resume_dir=run_dir), contains=("resumed checkpoint", "resume it with the recorded pattern"))
        with env(PI05_FUSION="random"):
            assert fm.resolve_train_spec(init_dir=recr7) == (R7, "PI05_FUSION*")   # the seed comes from the random init
        with env(PI05_FUSION="early"):
            assert fm.resolve_train_spec(init_dir=rec6) == (E6, "PI05_FUSION*")    # N from the init's record
        with env(PI05_FUSION="early"):
            assert fm.resolve_train_spec(init_dir=norec) == (E9, "PI05_FUSION*")   # module default without a record
        with env(PI05_FUSION="early", PI05_FUSION_LAYERS="6"):
            assert fm.resolve_train_spec(resume_dir=None, init_dir=rec9) == (E6, "PI05_FUSION*")   # explicit wins over the init
        with env():
            assert fm.resolve_train_spec(init_dir=recr7) == (R7, "init checkpoint")
            assert fm.resolve_train_spec(init_dir=norec) == (D, "default")
            assert fm.resolve_train_spec(init_dir=None) == (D, "default")
            assert fm.resolve_train_spec(resume_dir=norec, init_dir=recr7) == (D, "PI05_FUSION*")  # old resumed run: as before
        print("4. resolve_train_spec: resumed record authoritative, explicit wins over the init, init inherited, dense default ✓")

        sys.path.insert(0, str(HERE))
        import truncate_checkpoint_check as tcc  # the synthetic checkpoint of the torch-free test
        src, dst = tmp / "full", tmp / "trunc"
        src.mkdir()
        tcc.synthetic_checkpoint(src)
        r = subprocess.run([sys.executable, str(HERE.parent / "deploy" / "truncate_checkpoint.py"), str(src), str(dst), "--layers", "2"],
                           capture_output=True, text=True)
        assert r.returncode == 0, r.stdout + r.stderr
        back = fm.read_fusion_json(dst)
        assert back == FusionSpec("early", 2, 42, tcc.DEPTH), back
        with env():
            assert fm.resolve_checkpoint_spec(dst) == (back, "checkpoint")
        with env(PI05_FUSION="dense"):
            assert raises(lambda: fm.resolve_checkpoint_spec(dst))
        print("5. deploy/truncate_checkpoint.py writes a fusion.json that reads back as early / N (one schema for both writers) ✓")

    fm.check_prefix_against_spec(E9, "checkpoint", 9)
    fm.check_prefix_against_spec(D, "checkpoint", 0)
    fm.check_prefix_against_spec(D, "env", 9)        # the variables: PI0Pytorch.__init__ decides (dense accepted there)
    assert raises(lambda: fm.check_prefix_against_spec(D, "checkpoint", 9), contains=("records", "prefix_num_layers=9"))
    assert raises(lambda: fm.check_prefix_against_spec(E6, "checkpoint", 9))
    assert raises(lambda: fm.check_prefix_against_spec(R7, "checkpoint", 9))
    print("6. check_prefix_against_spec: a truncated build needs an early / N record ✓")
    print("all checks passed")


if __name__ == "__main__":
    main()
