"""Telling whether two pictures are the same to the eye, for tests and for redrawing a picture."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray


def changed(before: NDArray[np.uint8], after: NDArray[np.uint8], *, by: int = 2) -> NDArray[np.bool_]:
    """The pixels whose colour or alpha differs by more than ``by``. Fully see-through pixels have no colour."""
    if before.shape != after.shape:
        raise ValueError(f"the sizes differ: {before.shape[1::-1]} and {after.shape[1::-1]}")
    difference = np.abs(before.astype(int) - after.astype(int)).max(-1) > by
    return difference & ((before[..., 3] > 0) | (after[..., 3] > 0))


def same(before: NDArray[np.uint8], after: NDArray[np.uint8], *, share: float = 0.005, by: int = 2) -> bool:
    """Whether at most the ``share`` of pixels differs. Platforms round a few pixels differently."""
    return before.shape == after.shape and float(changed(before, after, by=by).mean()) <= share
