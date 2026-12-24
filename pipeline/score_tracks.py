"""Compares trajectories with DataFromSky's: HOTA, IDF1, identity switches and what happened to each vehicle.

HOTA follows Luiten et al. (2021) and IDF1 Ristani et al. (2016). Labels are points, so instead of box overlap the
similarity is 1 minus the centre distance, measured in box sizes (the square root of the box area).
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

THRESHOLDS = np.arange(0.05, 0.99, 0.05)
MATCH = 0.5  # similarity that counts as the same place, for everything except HOTA's own sweep
FRAMES_AT_ONCE = 20_000


@dataclass
class Comparison:
    """Numbers per video, and the matched rows (label row, track row, similarity) they are based on."""
    scores: dict[str, float]
    pairs: pd.DataFrame


def close_pairs(labels: pd.DataFrame, tracks: pd.DataFrame) -> pd.DataFrame:
    """Return every label and track position in the same frame with a similarity above zero."""
    parts = []
    label_frames, track_frames = labels.frame.to_numpy(), tracks.frame.to_numpy()
    label_order, track_order = np.argsort(label_frames, kind="stable"), np.argsort(track_frames, kind="stable")
    label_xy, track_xy = labels[["x", "y"]].to_numpy(np.float32), tracks[["x", "y"]].to_numpy(np.float32)
    size = np.sqrt(tracks.w.to_numpy() * tracks.h.to_numpy())
    for start in range(label_frames.min(), label_frames.max() + 1, FRAMES_AT_ONCE):
        limits = [start, start + FRAMES_AT_ONCE]
        a = label_order[slice(*np.searchsorted(label_frames[label_order], limits))]
        b = track_order[slice(*np.searchsorted(track_frames[track_order], limits))]
        first, last = (np.searchsorted(track_frames[b], label_frames[a], side) for side in ("left", "right"))
        counts = last - first
        label_rows = np.repeat(a, counts)
        track_rows = b[np.arange(counts.sum()) - np.repeat(np.cumsum(counts) - counts, counts) + np.repeat(first, counts)]
        similarity = 1 - np.linalg.norm(label_xy[label_rows] - track_xy[track_rows], axis=1) / size[track_rows]
        near = similarity > 0
        parts.append(pd.DataFrame({"label": label_rows[near], "track": track_rows[near], "similarity": similarity[near]}))
    return pd.concat(parts, ignore_index=True)


def assign_rows(left: np.ndarray, right: np.ndarray, value: np.ndarray) -> np.ndarray:
    """Pick pairs so that each left and right number is used once and the total value is largest."""
    left, right = np.unique(left, return_inverse=True)[1], np.unique(right, return_inverse=True)[1]
    alone = (np.bincount(left)[left] == 1) & (np.bincount(right)[right] == 1)
    rest = np.flatnonzero(~alone)
    count = left.max() + 1
    graph = coo_matrix((np.ones(len(rest)), (left[rest], right[rest] + count)), shape=(count + right.max() + 1,) * 2)
    group = connected_components(graph, directed=False)[1][left[rest]]
    rest = rest[np.argsort(group, kind="stable")]
    chosen = [np.flatnonzero(alone)]
    for part in np.split(rest, np.flatnonzero(np.diff(np.sort(group))) + 1) if len(rest) else []:
        rows, columns = np.unique(left[part], return_inverse=True)[1], np.unique(right[part], return_inverse=True)[1]
        table, index = np.zeros((rows.max() + 1, columns.max() + 1)), np.full((rows.max() + 1, columns.max() + 1), -1)
        table[rows, columns], index[rows, columns] = value[part], part
        picked = index[linear_sum_assignment(-table)]
        chosen.append(picked[picked >= 0])
    return np.sort(np.concatenate(chosen))


def compare(labels: pd.DataFrame, tracks: pd.DataFrame) -> Comparison:
    """Score trajectories against labels. Both need track_id, frame, x and y; tracks also w and h."""
    label_ids, label_names = pd.factorize(labels.track_id)
    track_ids, track_names = pd.factorize(tracks.track_id)
    label_sizes, track_sizes = np.bincount(label_ids), np.bincount(track_ids)
    pairs = close_pairs(labels, tracks)
    pairs["pair"] = label_ids[pairs.label].astype(np.int64) * len(track_names) + track_ids[pairs.track]

    # HOTA prefers matches between tracks that belong together over the whole video.
    totals = [np.bincount(pairs[side], pairs.similarity, len(table))[pairs[side]] for side, table in (("label", labels), ("track", tracks))]
    shared = (pairs.similarity / (totals[0] + totals[1] - pairs.similarity)).groupby(pairs.pair).transform("sum").to_numpy()
    aligned = shared / (label_sizes[label_ids[pairs.label]] + track_sizes[track_ids[pairs.track]] - shared)
    chosen = pairs.iloc[assign_rows(pairs.label.to_numpy(), pairs.track.to_numpy(), aligned * pairs.similarity.to_numpy())]

    detection, association = [], []
    for threshold in THRESHOLDS:
        pair, count = np.unique(chosen.pair[chosen.similarity >= threshold - 1e-9], return_counts=True)
        union = label_sizes[pair // len(track_names)] + track_sizes[pair % len(track_names)] - count
        found = max(count.sum(), 1)
        detection.append(found / (len(labels) + len(tracks) - found))
        association.append((count * count / union).sum() / found)
    detection, association = np.array(detection), np.array(association)

    near = pairs[pairs.similarity >= MATCH]
    pair, count = np.unique(near.pair, return_counts=True)
    same = count[assign_rows(pair // len(track_names), pair % len(track_names), count)].sum()

    matched = chosen[chosen.similarity >= MATCH].assign(
        label_id=lambda d: label_names[label_ids[d.label]], track_id=lambda d: track_names[track_ids[d.track]],
        frame=lambda d: labels.frame.to_numpy()[d.label]).sort_values(["label_id", "frame"], ignore_index=True)
    switched = (matched.label_id.diff() == 0) & (matched.track_id.diff() != 0)
    scores = {"HOTA": np.sqrt(detection * association).mean(), "DetA": detection.mean(), "AssA": association.mean(),
              "IDF1": 2 * same / (len(labels) + len(tracks)), "ID recall": same / len(labels), "ID precision": same / len(tracks),
              "labels found": len(matched) / len(labels), "positions labelled": len(matched) / len(tracks),
              "ID switches": int(switched.sum()), "labelled vehicles": len(label_names), "tracks": len(track_names)}
    return Comparison(scores, matched)


def describe_vehicles(labels: pd.DataFrame, tracks: pd.DataFrame, matched: pd.DataFrame) -> pd.DataFrame:
    """Return one row per labelled vehicle: how much of it was found, by how many tracks, and its main track."""
    sizes = labels.groupby("track_id").agg(type=("type", "first"), frames=("frame", "size"), start=("frame", "min"), end=("frame", "max"))
    parts = matched.groupby(["label_id", "track_id"]).size().rename("shared").reset_index().sort_values("shared", ascending=False)
    # A few frames on another vehicle's track are a brief mix-up, not a piece of this vehicle.
    parts = parts[parts.shared >= 5]
    main = parts.drop_duplicates("label_id").set_index("label_id")
    result = sizes.join(parts.groupby("label_id").shared.sum().rename("found")).join(parts.groupby("label_id").size().rename("pieces"))
    result = result.join(main.rename(columns={"track_id": "main_track", "shared": "main_found"}))
    result[["found", "pieces", "main_found"]] = result[["found", "pieces", "main_found"]].fillna(0)
    result["main_type"] = result.main_track.map(tracks.drop_duplicates("track_id").set_index("track_id").type.astype(object))
    result["shared_track"] = result.main_track.notna() & result.main_track.duplicated(keep=False)
    return result
