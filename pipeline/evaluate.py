"""Compares detections with DataFromSky centre points."""
import numpy as np
import pandas as pd
from scipy.ndimage import binary_dilation
from scipy.optimize import linear_sum_assignment

from pipeline.detections import Detections

BOX_MARGIN = 1.1  # a label may sit slightly outside the box, e.g. on vehicles cut off by the image edge
NO_MATCH = 1e6
ROAD_CELL = 20  # pixels
MIN_LABELS_PER_ROAD_CELL = 200


def match_labels(points: np.ndarray, detections: Detections) -> tuple[np.ndarray, np.ndarray]:
    """Pair labels one-to-one with boxes that contain them; return (label indices, box indices)."""
    boxes = detections.boxes
    centers = (boxes[:, :2] + boxes[:, 2:]) / 2
    half_sizes = (boxes[:, 2:] - boxes[:, :2]) / 2 * BOX_MARGIN
    # Distance from box centre, where 1 means the label is on the box border.
    offsets = np.abs(points[:, None] - centers[None]) / half_sizes[None]
    cost = np.where((offsets <= 1).all(axis=2), np.linalg.norm(offsets, axis=2), NO_MATCH)
    label_ids, box_ids = linear_sum_assignment(cost)
    valid = cost[label_ids, box_ids] < NO_MATCH
    return label_ids[valid], box_ids[valid]


def road_mask(labels: pd.DataFrame, width: int, height: int) -> np.ndarray:
    """Grid cells where DataFromSky regularly has labels, so an unmatched box there is suspicious."""
    bins = (np.arange(0, height + ROAD_CELL, ROAD_CELL), np.arange(0, width + ROAD_CELL, ROAD_CELL))
    counts = np.histogram2d(labels.y, labels.x, bins=bins)[0]
    return binary_dilation(counts >= MIN_LABELS_PER_ROAD_CELL)


def on_road(boxes: np.ndarray, mask: np.ndarray) -> np.ndarray:
    columns, rows = ((boxes[:, :2] + boxes[:, 2:]) / 2 // ROAD_CELL).astype(int).T
    return mask[rows.clip(0, mask.shape[0] - 1), columns.clip(0, mask.shape[1] - 1)]


def keep_above(detections: Detections, min_score: float) -> Detections:
    kept = detections.scores >= min_score
    return Detections(detections.boxes[kept], detections.scores[kept], detections.classes[kept])


def score_frame(points: np.ndarray, detections: Detections) -> tuple[pd.DataFrame, np.ndarray]:
    """Return one row per label (found, predicted class, centre error) and the boxes left unmatched."""
    label_ids, box_ids = match_labels(points, detections)
    centers = (detections.boxes[box_ids, :2] + detections.boxes[box_ids, 2:]) / 2
    found = np.zeros(len(points), dtype=bool)
    predicted = np.full(len(points), None, dtype=object)
    error_px = np.full(len(points), np.nan)
    found[label_ids] = True
    predicted[label_ids] = detections.classes[box_ids]
    error_px[label_ids] = np.linalg.norm(centers - points[label_ids], axis=1)
    unmatched = np.delete(detections.boxes, box_ids, axis=0)
    return pd.DataFrame({"found": found, "predicted": predicted, "error_px": error_px}), unmatched


def match_table(labels: pd.DataFrame, boxes: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Match saved boxes to labels over many frames; return labels with their match, and unmatched boxes."""
    boxes = boxes.reset_index(drop=True)
    box_rows = boxes.groupby("frame").indices
    corners, scores, classes = boxes[["x1", "y1", "x2", "y2"]].to_numpy(), boxes.score.to_numpy(), boxes.detected.to_numpy()
    points = labels[["x", "y"]].to_numpy()
    matched_box = np.full(len(labels), -1)
    for frame, rows in labels.groupby("frame").indices.items():
        if frame in box_rows:
            candidates = box_rows[frame]
            label_ids, box_ids = match_labels(points[rows], Detections(corners[candidates], scores[candidates], classes[candidates]))
            matched_box[rows[label_ids]] = candidates[box_ids]
    found = matched_box >= 0
    predicted = np.where(found, classes[matched_box], None)
    return labels.assign(found=found, predicted=predicted, box=matched_box), boxes.drop(index=matched_box[found])


def score_detections(labels: pd.DataFrame, boxes: pd.DataFrame, ignored: pd.DataFrame) -> pd.DataFrame:
    """Decide for every box, best score first, whether it is right; boxes centred in an ignore area do not count.

    Adds `label` (row number in `labels`, or -1) and `counts` (False if the box should be left out).
    """
    boxes = boxes.sort_values("score", ascending=False, kind="stable").reset_index(drop=True)
    corners, points = boxes[["x1", "y1", "x2", "y2"]].to_numpy(), labels[["x", "y"]].to_numpy()
    centers, areas = (corners[:, :2] + corners[:, 2:]) / 2, ignored[["x1", "y1", "x2", "y2"]].to_numpy()
    half_sizes = (corners[:, 2:] - corners[:, :2]) / 2 * BOX_MARGIN
    label_rows, area_rows = labels.groupby("frame").indices, ignored.groupby("frame").indices
    matched, counts = np.full(len(boxes), -1), np.ones(len(boxes), dtype=bool)
    nothing = np.array([], dtype=int)
    for frame, rows in boxes.groupby("frame").indices.items():
        open_labels = label_rows.get(frame, nothing)
        offsets = np.abs(points[open_labels][None] - centers[rows][:, None]) / half_sizes[rows][:, None]
        distance = np.where((offsets <= 1).all(axis=2), np.linalg.norm(offsets, axis=2), np.inf)
        for i, row in enumerate(rows):
            if len(open_labels) and np.isfinite(distance[i]).any():
                nearest = distance[i].argmin()
                matched[row] = open_labels[nearest]
                distance[:, nearest] = np.inf
        area = areas[area_rows.get(frame, nothing)]
        in_area = ((centers[rows][:, None] >= area[None, :, :2]) & (centers[rows][:, None] <= area[None, :, 2:])).all(axis=2).any(axis=1)
        counts[rows] = (matched[rows] >= 0) | ~in_area
    return boxes.assign(label=matched, counts=counts)


def average_precision(labels: pd.DataFrame, scored: pd.DataFrame, class_name: str) -> float:
    """Area under the precision-recall curve of one class, with a label's centre inside the box as a match.

    Every vehicle has the same weight, however long it is visible; otherwise one waiting truck decides the score.
    """
    label_weights = 1 / labels.groupby("track_id").frame.transform("size").to_numpy()
    mine = scored[scored.counts & (scored.detected == class_name)]
    matched = mine.label.to_numpy()
    is_right = (matched >= 0) & (labels.type.to_numpy()[matched] == class_name)
    weights = np.where(matched >= 0, label_weights[matched], label_weights.mean())
    right = np.cumsum(weights * is_right)
    precision = np.maximum.accumulate((right / np.cumsum(weights))[::-1])[::-1]
    total = label_weights[(labels.type == class_name).to_numpy()].sum()
    return float((precision * weights)[is_right].sum() / total) if total else float("nan")
