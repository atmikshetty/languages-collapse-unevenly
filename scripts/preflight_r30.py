"""Read-only CPU check against the native R30 artifact on an existing prepared root.
Invoke with the path holding data/ and runs/. A matching summary cannot prove that
a newly reconstructed training pool has the same content as the historical pool.
"""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from collapse import config as C, data, mix


def verify(root, archive_root=None):
    recipe = C.PHASES[C.MATCHED_REAL]
    arm = C.ARMS[recipe.arms[0]]
    archive = (archive_root or root) / "runs/p2gate-native-v1/apertus-0.5b/P2_R-s0/gen1/train.json"
    historical = REPO / "runs/volume" / archive.relative_to(archive_root or root)
    if hashlib.sha256(archive.read_bytes()).digest() != hashlib.sha256(historical.read_bytes()).digest():
        raise ValueError("native training reference differs from the saved R30 record")
    baseline = json.loads(archive.read_text())
    if (baseline["model"], baseline["arm"], baseline["seed"], baseline["gen"]) != (
        recipe.model,
        arm.name,
        0,
        1,
    ):
        raise ValueError("unexpected native real reference")
    result = {}
    for lang in C.LANGS:
        src = root / "data" / lang
        meta = json.loads((src / "meta.json").read_text())
        if meta != json.loads((REPO / "runs/data_meta.json").read_text())[lang]:
            raise ValueError(f"{lang}: original preparation summary mismatch")
        train, off = data.read_docs(src / "train")
        if (len(train) != meta["train_tokens"] or len(off) != meta["train_docs"] + 1 or off[0] != 0
                or off[-1] != len(train) or not np.all(np.diff(off) > 0)):
            raise ValueError(f"{lang}: invalid training archive boundaries")
        held, offsets = data.read_docs(src / "heldout")
        path = REPO / f"runs/analysis/phase1/heldout/{lang}.npz"
        if hashlib.sha256(path.read_bytes()).hexdigest() != json.loads(
            path.with_suffix(".meta.json").read_text()
        )["npz_sha256"]:
            raise ValueError(f"{lang}: archived held-out digest mismatch")
        with np.load(path) as manifest:
            np.testing.assert_array_equal(held, manifest["token_ids"])
            np.testing.assert_array_equal(offsets, manifest["token_offsets"])
            np.testing.assert_array_equal(np.load(src / "heldout_tail.npy"), manifest["tail"])
        docs = mix.take_budget(
            mix.real_docs(root, lang, 1, recipe.tokens_per_gen), int(arm.shares[lang] * recipe.tokens_per_gen)
        )
        n = mix.loss_tokens(docs)
        ref = baseline["mix_counts"][lang]
        if not (
            len(docs) == ref["docs"] == ref["real_docs"]
            and n == ref["loss_tokens"] == ref["real_loss_tokens"]
        ):
            raise ValueError(f"{lang}: selected slice fails native R30 count check")
        digest = hashlib.sha256()
        for tokens, start in docs:
            # Include boundaries and target masks in addition to ordered uint32 IDs.
            digest.update(np.asarray([len(tokens), start], dtype="<u8").tobytes())
            digest.update(np.asarray(tokens, dtype="<u4").tobytes())
        result[lang] = {"docs": len(docs), "loss_tokens": n, "ordered_slice_sha256": digest.hexdigest()}
    return result


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root", type=Path)
    print(json.dumps(verify(ap.parse_args().root), indent=2))
