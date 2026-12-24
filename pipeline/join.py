"""Joins pieces of tracks that belong to one vehicle, usually because something drove or stood in front of it."""
from dataclasses import dataclass

import numpy as np
import pandas as pd

from pipeline.score_tracks import assign_rows

END_FRAMES = 15  # frames at the end of a piece used to estimate its position and speed
BORDER = 8  # pixels; a vehicle whose box touches the image border has left or is arriving
MOVING = 0.5  # box sizes per second; from here on the direction of movement is reliable


@dataclass(frozen=True)
class JoinSettings:
    longest_gap: int = 90  # frames
    distance: float = 0.7  # largest distance from the expected position, in box sizes
    size_ratio: float = 1.6
    smallest: float = 25.0  # pixels; smaller vehicles are too alike and too close together to join
    fast: float = 1.5  # box sizes per second; from here on a hidden vehicle is expected to have kept moving


def describe_ends(tracks: pd.DataFrame, last: bool) -> pd.DataFrame:
    """Return frame, position, speed and size at the start or end of every track, from its outermost frames."""
    outer = tracks[(tracks.groupby("track_id").cumcount(ascending=not last) < END_FRAMES).to_numpy()]
    groups = outer.groupby("track_id")
    result = groups[["x", "y", "w", "h"]].mean()
    result["frame"] = groups.frame.max() if last else groups.frame.min()
    centered = outer.frame - outer.track_id.map(groups.frame.mean())
    spread = (centered ** 2).groupby(outer.track_id).sum().clip(lower=1)
    for axis in ("x", "y"):
        result[f"v{axis}"] = (centered * outer[axis]).groupby(outer.track_id).sum() / spread
    result["size"] = np.sqrt(result.w * result.h)
    return result


def inside_image(ends: pd.DataFrame, image_size: tuple[int, int]) -> pd.DataFrame:
    width, height = image_size
    return ends[(ends.x - ends.w / 2 >= BORDER) & (ends.x + ends.w / 2 <= width - BORDER) & (ends.y + ends.h / 2 <= height - BORDER)]


def candidates(ends: pd.DataFrame, starts: pd.DataFrame, longest_gap: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return, row by row, every end with every start that follows it within the longest gap."""
    first = np.searchsorted(starts.frame, ends.frame, side="right")
    counts = np.searchsorted(starts.frame, ends.frame + longest_gap, side="right") - first
    offsets = np.arange(counts.sum()) - np.repeat(np.cumsum(counts) - counts, counts)
    return ends.iloc[np.repeat(np.arange(len(ends)), counts)].reset_index(), starts.iloc[offsets + np.repeat(first, counts)].reset_index()


def join_pieces(tracks: pd.DataFrame, image_size: tuple[int, int], settings: JoinSettings = JoinSettings()) -> pd.DataFrame:
    """Give pieces of the same vehicle one track id: a piece continues another that ended close by shortly before."""
    ends = inside_image(describe_ends(tracks, last=True), image_size)
    starts = inside_image(describe_ends(tracks, last=False), image_size).sort_values("frame")
    end, start = candidates(ends, starts, settings.longest_gap)
    size, gap = np.sqrt(end["size"] * start["size"]), start.frame - end.frame

    # A slow vehicle may have stopped at any point while hidden; a fast one has kept going.
    moved = np.stack([start.x - end.x, start.y - end.y])
    speed = np.stack([end.vx + start.vx, end.vy + start.vy]) / 2
    slowest = np.minimum(np.hypot(end.vx, end.vy), np.hypot(start.vx, start.vy)) * 30 / size
    misses = [np.hypot(*(moved - share * gap.to_numpy() * speed)) / size for share in (0, 0.25, 0.5, 0.75, 1)]
    miss = np.where(slowest < settings.fast, np.minimum.reduce(misses), misses[-1])
    turned = (end.vx * start.vx + end.vy * start.vy < 0) & (slowest > MOVING)
    ratio = np.exp(np.abs(np.log(end["size"] / start["size"])))
    good = np.flatnonzero((miss <= settings.distance) & (ratio <= settings.size_ratio) & (size >= settings.smallest) & ~turned)
    if not len(good):
        return tracks
    value = 2 - miss[good] / settings.distance - 0.5 * gap.to_numpy()[good] / settings.longest_gap
    first, second = end.track_id.to_numpy()[good], start.track_id.to_numpy()[good]
    chosen = assign_rows(first, second, value)

    previous = dict(zip(second[chosen], first[chosen]))
    names = {track: track for track in tracks.track_id.unique()}
    for piece in starts.index:  # in order of time, so a chain of pieces gets the name of its first one
        if piece in previous:
            names[piece] = names[previous[piece]]
    return tracks.assign(track_id=tracks.track_id.map(names)).sort_values(["track_id", "frame"], ignore_index=True)
