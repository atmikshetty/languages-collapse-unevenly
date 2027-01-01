"""Content binding shared by CPU staging and the registered worker."""
import hashlib
import json
from pathlib import Path

from . import config as C

MODEL = C.PHASES[C.QWEN_PHASE].model
FAMILY = Path("families") / MODEL
BASE_FILES = ("model.safetensors", "config.json", "generation_config.json", "tokenizer.json",
              "tokenizer_config.json", "vocab.json", "merges.txt")
WEIGHTS_SHA = "a961db72e75d52b18e6b0c9d379e51a26973b233385e0e127fdda7d648aec796"
REPLAY_ID = "1daa6a509c989c6bd19e6ac39455671371f0f27c677130c7e612508ae505771d"
APERTUS_BASE = Path("families/apertus-0.5b/base")
APERTUS_FILES = ("model.safetensors", "config.json", "generation_config.json", "tokenizer.json",
                 "tokenizer_config.json", "special_tokens_map.json")
NATIVE_RECORD = Path("runs/p2gate-native-v1/apertus-0.5b/P2_R-s0/gen1/train.json")


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def inputs(phase):
    qwen = phase == C.QWEN_PHASE
    if not qwen and phase != C.MATCHED_REAL:
        raise ValueError("unknown snapshot phase")
    root = FAMILY if qwen else Path()
    yield root / "data/belebele.json"
    if qwen:
        yield from (root / "base" / name for name in BASE_FILES)
    else:
        yield NATIVE_RECORD
    for lang in C.LANGS:
        names = ["train.bin", "train_offsets.npy", "heldout.bin", "heldout_offsets.npy",
                 "heldout_tail.npy", "meta.json"]
        if qwen:
            names += ["prefix.npy", "wordfreq.json", "heldout_units.npz", "family.json",
                      "shared_tail.bin", "shared_tail_offsets.npy"]
        yield from (root / "data" / lang / name for name in names)


def validate_manifest(phase, manifest):
    import re
    if phase == C.MATCHED_REAL and manifest.get("version") == 2:
        base = manifest["base"]
        candidate = {**manifest, "version": 1}
        del candidate["base"]
        if identity(candidate) != REPLAY_ID:
            raise ValueError("historical replay candidate differs from the approved pair")
        if (set(base) != {str(APERTUS_BASE / name) for name in APERTUS_FILES}
                or base[str(APERTUS_BASE / "model.safetensors")] !=
                "65a875ce0bbf228c67c91e2c4f7f5d1501b9bcd0d0398027498c366b4886fb1b"):
            raise ValueError("wrong frozen Apertus reconstruction base")
        return
    if manifest.get("phase") != phase or manifest.get("version") != 1:
        raise ValueError("invalid snapshot identity")
    hashes = manifest["files"]
    if set(hashes) != {str(p) for p in inputs(phase)} or not all(
        re.fullmatch("[0-9a-f]{64}", h) for h in hashes.values()
    ):
        raise ValueError("incomplete snapshot binding")
    if phase == C.QWEN_PHASE:
        if manifest["revision"] != C.QWEN_REVISION or hashes[str(FAMILY / "base/model.safetensors")] != WEIGHTS_SHA:
            raise ValueError("unexpected Qwen checkpoint")
    elif manifest.get("historical_authentication") != "independent-original-slice-digests":
        raise ValueError("registered D requires independently authenticated historical slice digests")


def verify_files(root, phase, manifest):
    validate_manifest(phase, manifest)
    if phase == C.QWEN_PHASE and set(p.name for p in (root / FAMILY / "base").iterdir()) != set(BASE_FILES):
        raise ValueError("unexpected file set in staged base checkpoint")
    for rel, expected in (manifest["files"] | manifest.get("base", {})).items():
        if sha(root / rel) != expected:
            raise ValueError(f"staged file differs from CPU snapshot: {rel}")


def identity(manifest):
    return hashlib.sha256(json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def bind_run(root, phase, manifest, *, create=True):
    """Do not resume unbound or different-snapshot training artifacts."""
    folder = root / "runs" / C.PHASES[phase].run_name
    marker = folder / "input_snapshot.sha256"
    digest = identity(manifest)
    if marker.exists():
        if marker.read_text().strip() != digest:
            raise ValueError("existing results belong to a different input snapshot")
    elif create:
        folder.mkdir(exist_ok=True, parents=True)
        if any(folder.iterdir()):
            raise ValueError("existing results have no input snapshot binding")
        with marker.open("x") as f:
            f.write(digest + "\n")
    else:
        raise ValueError("missing CPU staging receipt in run directory")
