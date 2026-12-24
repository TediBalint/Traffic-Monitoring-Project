"""Turns linked boxes into trajectories: moving vehicles only, one class each, and a position in every frame."""
import numpy as np
import pandas as pd

MIN_MOVEMENT = 50.0  # pixels between the furthest positions; parked vehicles only jitter
MIN_FRAMES = 5
SIZES = ["x", "y", "w", "h"]
# DataFromSky's point lies below the box centre, closer to the road. Share of the box height, measured on this video.
POINT_BELOW_CENTRE = 0.15


def to_tracks(detections: pd.DataFrame, track_ids: np.ndarray) -> pd.DataFrame:
    """Return one row per linked box, with its centre and size, sorted by track and frame."""
    linked = detections[track_ids >= 0]
    return pd.DataFrame({
        "track_id": track_ids[track_ids >= 0], "frame": linked.frame.to_numpy(),
        "x": ((linked.x1 + linked.x2) / 2).to_numpy(), "y": ((linked.y1 + linked.y2) / 2).to_numpy(),
        "w": (linked.x2 - linked.x1).to_numpy(), "h": (linked.y2 - linked.y1).to_numpy(),
        "score": linked.score.to_numpy(), "detected": linked.detected.to_numpy(),
    }).sort_values(["track_id", "frame"], ignore_index=True)


def moving_only(tracks: pd.DataFrame) -> pd.DataFrame:
    """Drop tracks that never really move, such as parked vehicles, and tracks of only a few frames."""
    groups = tracks.groupby("track_id")
    ends = groups[["x", "y"]].agg(["min", "max"])
    movement = np.hypot(ends["x", "max"] - ends["x", "min"], ends["y", "max"] - ends["y", "min"])
    kept = movement.index[(movement >= MIN_MOVEMENT) & (groups.size() >= MIN_FRAMES)]
    return tracks[tracks.track_id.isin(kept)].reset_index(drop=True)


def vote_classes(tracks: pd.DataFrame) -> pd.Series:
    """Return one class per track: the one with the highest total score over all its boxes."""
    totals = tracks.groupby(["track_id", "detected"], observed=True).score.sum()
    return totals.reset_index().sort_values("score").drop_duplicates("track_id", keep="last").set_index("track_id").detected


def fill_gaps(tracks: pd.DataFrame) -> pd.DataFrame:
    """Add straight-line positions for frames in which a vehicle was not seen, marked as `estimated`."""
    ids, frames = tracks.track_id.to_numpy(), tracks.frame.to_numpy()
    steps = np.where(ids[1:] == ids[:-1], frames[1:] - frames[:-1], 1)
    source = np.repeat(np.arange(len(tracks)), np.append(steps, 1))
    offset = np.arange(len(source)) - np.append(0, np.cumsum(np.append(steps, 1)))[source]
    share = (offset / np.append(steps, 1)[source])[:, None]
    values = tracks[SIZES].to_numpy()
    following = np.minimum(source + 1, len(tracks) - 1)
    filled = values[source] * (1 - share) + np.where(offset[:, None] > 0, values[following], 0) * share
    return pd.DataFrame(filled.astype(np.float32), columns=SIZES).assign(
        track_id=ids[source], frame=(frames[source] + offset).astype(np.int32), estimated=offset > 0)


def finish(tracks: pd.DataFrame) -> pd.DataFrame:
    """Return the final trajectories: track_id, type, frame, x, y, w, h, estimated.

    The point (x, y) lies a little below the centre of the box, as in DataFromSky's data.
    """
    tracks = moving_only(tracks)
    classes = vote_classes(tracks)
    filled = fill_gaps(tracks)
    filled["type"] = pd.Categorical(filled.track_id.map(classes.astype(object)))
    return filled.assign(y=filled.y + POINT_BELOW_CENTRE * filled.h)
