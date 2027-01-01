"""ByteTrack: links the boxes of consecutive frames into tracks.

Zhang et al., "ByteTrack: Multi-Object Tracking by Associating Every Detection Box" (2022). Written from the paper;
unlike the original, the motion model follows width and height instead of height and shape.
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

from pipeline.job import report

IMPOSSIBLE = 1e3
# Uncertainty of position and speed, relative to the size of the box. Values from the paper's code.
POSITION_NOISE, SPEED_NOISE = 1 / 20, 1 / 160


@dataclass(frozen=True)
class TrackerSettings:
    confident: float = 0.5  # boxes above this are matched first
    lowest: float = 0.1  # boxes below this are never used
    start: float = 0.6  # a box needs this score to start a track
    overlap: float = 0.3  # smallest overlap times score for confident boxes
    weak_overlap: float = 0.5  # smallest overlap for weak boxes
    new_overlap: float = 0.3  # smallest overlap times score for a track seen only once
    keep_lost: int = 8  # frames a track waits for its vehicle to reappear; longer gaps are joined afterwards
    crowded: float = 0.3  # a box overlapping a tracked vehicle more than this does not start a track


# ByteTrack as published, to compare with.
PLAIN_BYTETRACK = TrackerSettings(overlap=0.2, keep_lost=30, crowded=1.0)


class Tracks:
    """All current tracks, one row each. The Kalman filter treats x, y, width and height separately, which its
    noise model allows, so a few arrays are enough."""

    def __init__(self) -> None:
        self.ids, self.last_seen = np.empty(0, dtype=int), np.empty(0, dtype=int)
        self.confirmed = np.empty(0, dtype=bool)
        self.value, self.speed = np.empty((0, 4)), np.empty((0, 4))
        self.value_var, self.shared_var, self.speed_var = np.empty((0, 4)), np.empty((0, 4)), np.empty((0, 4))

    def keep(self, rows: np.ndarray) -> None:
        for name, column in vars(self).items():
            setattr(self, name, column[rows])

    def add(self, ids: np.ndarray, boxes: np.ndarray, frame: int, confirmed: bool) -> None:
        scale, count = box_scale(boxes), len(boxes)
        new = {"ids": ids, "last_seen": np.full(count, frame), "confirmed": np.full(count, confirmed), "value": boxes,
               "speed": np.zeros((count, 4)), "value_var": (2 * POSITION_NOISE * scale) ** 2,
               "shared_var": np.zeros((count, 4)), "speed_var": (10 * SPEED_NOISE * scale) ** 2}
        for name, column in new.items():
            setattr(self, name, np.concatenate([getattr(self, name), column]))

    def predict(self, frame: int) -> None:
        """Move every track one frame ahead. The size of a lost track stays as it was."""
        self.speed[self.last_seen < frame - 1, 2:] = 0
        scale = box_scale(self.value)
        self.value = self.value + self.speed
        self.value_var = self.value_var + 2 * self.shared_var + self.speed_var + (POSITION_NOISE * scale) ** 2
        self.shared_var = self.shared_var + self.speed_var
        self.speed_var = self.speed_var + (SPEED_NOISE * scale) ** 2

    def update(self, rows: np.ndarray, boxes: np.ndarray, frame: int) -> None:
        """Correct the given tracks with the boxes they were matched to."""
        total = self.value_var[rows] + (POSITION_NOISE * box_scale(self.value[rows])) ** 2
        gain, speed_gain = self.value_var[rows] / total, self.shared_var[rows] / total
        error = boxes - self.value[rows]
        self.value[rows] += gain * error
        self.speed[rows] += speed_gain * error
        self.speed_var[rows] -= speed_gain * self.shared_var[rows]
        self.value_var[rows] *= 1 - gain
        self.shared_var[rows] *= 1 - gain
        self.last_seen[rows], self.confirmed[rows] = frame, True


def box_scale(boxes: np.ndarray) -> np.ndarray:
    """Width and height of each box, for x and y as well as for width and height themselves."""
    return np.maximum(boxes[:, [2, 3, 2, 3]], 1.0)


def overlaps(first: np.ndarray, second: np.ndarray) -> np.ndarray:
    """Intersection over union between two sets of boxes given as centre and size."""
    first, second = first[:, None], second[None]
    ends = np.minimum(first[..., :2] + first[..., 2:] / 2, second[..., :2] + second[..., 2:] / 2)
    starts = np.maximum(first[..., :2] - first[..., 2:] / 2, second[..., :2] - second[..., 2:] / 2)
    shared = np.maximum(ends - starts, 0).prod(axis=2)
    return shared / (first[..., 2] * first[..., 3] + second[..., 2] * second[..., 3] - shared + 1e-9)


def match(similarity: np.ndarray, lowest: float) -> tuple[np.ndarray, np.ndarray]:
    """Pair rows with columns one-to-one for the largest total similarity, using only pairs above `lowest`."""
    if not similarity.size:
        return np.empty(0, dtype=int), np.empty(0, dtype=int)
    rows, columns = linear_sum_assignment(np.where(similarity >= lowest, 1 - similarity, IMPOSSIBLE))
    valid = similarity[rows, columns] >= lowest
    return rows[valid], columns[valid]


def link_boxes(detections: pd.DataFrame, settings: TrackerSettings = TrackerSettings()) -> np.ndarray:
    """Return a track id for every detection, or -1. Detections must be sorted by frame."""
    corners = detections[["x1", "y1", "x2", "y2"]].to_numpy(dtype=float)
    boxes = np.hstack([(corners[:, :2] + corners[:, 2:]) / 2, corners[:, 2:] - corners[:, :2]])
    scores, frames = detections.score.to_numpy(dtype=float), detections.frame.to_numpy()
    assigned = np.full(len(boxes), -1)
    tracks, next_id = Tracks(), 0
    first, last = frames[0], frames[-1]
    borders = np.searchsorted(frames, np.arange(first, last + 2))

    for frame in range(first, last + 1):
        report((frame - first) / (last + 1 - first))
        rows = np.arange(borders[frame - first], borders[frame - first + 1])
        strong = rows[scores[rows] >= settings.confident]
        weak = rows[(scores[rows] >= settings.lowest) & (scores[rows] < settings.confident)]
        tracks.predict(frame)

        # Confident boxes first, then weak boxes for tracks that were visible a moment ago.
        known = np.flatnonzero(tracks.confirmed)
        similarity = overlaps(tracks.value[known], boxes[strong]) * scores[strong]
        a, b = match(similarity, settings.overlap)
        pairs = [(known[a], strong[b])]
        left, strong = np.delete(known, a), np.delete(strong, b)
        left = left[tracks.last_seen[left] == frame - 1]
        a, b = match(overlaps(tracks.value[left], boxes[weak]), settings.weak_overlap)
        pairs.append((left[a], weak[b]))
        # Tracks seen only once must be seen again right away, or they are dropped.
        unsure = np.flatnonzero(~tracks.confirmed)
        a, b = match(overlaps(tracks.value[unsure], boxes[strong]) * scores[strong], settings.new_overlap)
        pairs.append((unsure[a], strong[b]))
        strong = np.delete(strong, b)

        track_rows, box_rows = (np.concatenate(part) for part in zip(*pairs))
        tracks.update(track_rows, boxes[box_rows], frame)
        assigned[box_rows] = tracks.ids[track_rows]
        tracks.keep(tracks.confirmed & (frame - tracks.last_seen <= settings.keep_lost))
        new = strong[scores[strong] >= settings.start]
        # A second box on a tracked vehicle, for example around the part beside a pole, is not a new vehicle.
        visible = tracks.value[tracks.last_seen == frame]
        if len(new) and len(visible):
            new = new[overlaps(boxes[new], visible).max(axis=1) <= settings.crowded]
        assigned[new] = np.arange(next_id, next_id + len(new))
        tracks.add(assigned[new], boxes[new], frame, confirmed=frame == first)
        next_id += len(new)
    return assigned
