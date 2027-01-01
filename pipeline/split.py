"""Divides a video into training, validation and test parts by whole blocks of time."""
import numpy as np

from pipeline.job import FPS, FRAMES

HOUR = min(3600 * FPS, FRAMES)  # a shorter video is divided as if it were one hour
# Held-out minutes of every hour. Chosen from label counts, because here both parts get some of every rare class.
BLOCK_START, BLOCK_END = HOUR * 38 // 60, HOUR * 48 // 60
GUARD = 30 * FPS  # skipped around held-out blocks, so the same vehicles are not on both sides


def split_of(frames: np.ndarray) -> np.ndarray:
    """Return "train", "val", "test" or "unused" for each frame index.

    Even hours give validation blocks and odd hours give test blocks, so both see all conditions.
    """
    hour, offset = np.divmod(frames, HOUR)
    held_out = (offset >= BLOCK_START) & (offset < BLOCK_END)
    guard = (offset >= BLOCK_START - GUARD) & (offset < BLOCK_END + GUARD)
    return np.select([held_out & (hour % 2 == 0), held_out, guard], ["val", "test", "unused"], "train")
