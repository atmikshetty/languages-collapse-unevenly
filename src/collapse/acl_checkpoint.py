"""Lossless Qwen checkpoint archive anchored to the original pinned bf16 weights.

The gzip payload contains the trained safetensors header followed by the trained
data XORed with the base data, aligned at their respective first tensor bytes.
The same transform reconstructs the original file, including its exact header.
"""
import gzip
import hashlib

import numpy as np


SUFFIX = ".xor.gz"


def _header(source):
    prefix = source.read(8)
    length = int.from_bytes(prefix, "little")
    if len(prefix) != 8 or not 0 < length <= 100_000_000:
        raise ValueError("invalid safetensors header length")
    header = source.read(length)
    if len(header) != length:
        raise ValueError("truncated safetensors header")
    return prefix + header


def _transform(source, base):
    yield _header(source)
    _header(base)
    while data := source.read(4 * 1024 * 1024):
        reference = base.read(len(data)).ljust(len(data), b"\0")
        yield np.bitwise_xor(np.frombuffer(data, np.uint8), np.frombuffer(reference, np.uint8)).tobytes()


def reconstruct(archive, base_path, output=None):
    digest = hashlib.sha256()
    with gzip.open(archive, "rb") as source, base_path.open("rb") as base:
        for chunk in _transform(source, base):
            digest.update(chunk)
            if output is not None:
                output.write(chunk)
    return digest.hexdigest()

