"""Deterministic, order-independent hierarchical random seeds."""
from __future__ import annotations

from hashlib import sha256
from typing import Any

import numpy as np


def derive_seed(master_seed: int, *parts: Any) -> int:
    """Return a stable unsigned 63-bit seed for a semantic path.

    No use is made of Python's randomized ``hash``.  Adding a new loop or
    changing execution order therefore does not perturb existing streams.
    """

    tokens = [str(int(master_seed)), *(str(p) for p in parts)]
    digest = sha256("\x1f".join(tokens).encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big") & ((1 << 63) - 1)


def rng(master_seed: int, *parts: Any) -> np.random.Generator:
    return np.random.default_rng(derive_seed(master_seed, *parts))


def short_hash(*parts: Any, length: int = 12) -> str:
    payload = "\x1f".join(str(p) for p in parts).encode("utf-8")
    return sha256(payload).hexdigest()[:length]
