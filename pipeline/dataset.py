"""Builds detector training data: teacher boxes with DataFromSky classes, plus areas to ignore.

Usage: python -m pipeline.dataset
"""
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from pipeline.evaluate import match_table
from pipeline.job import LABELS, VIDEO, save_table
from pipeline.labels import load_labels
from pipeline.split import FPS

VIDEO_NAME = VIDEO.stem
BENCHMARK = Path("data/benchmark") / VIDEO_NAME
EXCLUDED_TRACKS = Path("pipeline/reviews") / f"{VIDEO_NAME}.csv"
OUTPUT = Path("data/training") / VIDEO_NAME

TEACHER = "YOLOX-x both"
CLASSES = ["Car", "Van", "Light Truck", "Heavy Vehicle", "Bus", "Motorcycle", "Bicycle", "Pedestrian"]
# A label may only take a teacher box of a compatible kind. Labels continue behind other vehicles, so a hidden
# pedestrian would otherwise get the box of the truck in front.
COMPATIBLE = [
    (["Car", "Van", "Light Truck", "Heavy Vehicle", "Bus"], ["car", "truck", "bus"]),
    (["Motorcycle", "Bicycle"], ["motorcycle", "bicycle"]),
    (["Pedestrian"], ["person"]),
]
CONFIDENT_SCORE = 0.25
LOWEST_SCORE = 0.1  # weak boxes count only if a label agrees; otherwise the area is ignored
NEIGHBOURS = 15
NEIGHBOUR_RADIUS = 60  # pixels; size depends strongly on the place in the image
MIN_NEIGHBOURS = 5  # with fewer nearby boxes there is nothing to compare with, so the box is trusted
MAX_SIZE_RATIO = 2.0  # how far width or height may be from similar boxes nearby
DEFAULT_SIZE = 60.0  # pixels, for a class without a single box to learn a size from
CORNERS = ["x1", "y1", "x2", "y2"]


def load_excluded_tracks() -> set[int]:
    """Return the tracks rejected by eye. A video that nobody reviewed has none."""
    return set(pd.read_csv(EXCLUDED_TRACKS).track_id) if EXCLUDED_TRACKS.exists() else set()


def build(labels: pd.DataFrame, teacher: pd.DataFrame, excluded_tracks: set[int]) -> pd.DataFrame:
    """Return one row per object or ignore area.

    `status` is "train" for usable boxes. Anything else is an area to ignore, and says why.
    """
    labels, unlabelled = _match(labels, teacher)
    boxed = labels[labels.status != "no box"]
    expected, comparable = _expected_sizes(labels, boxed)

    size_ratio = np.exp(np.abs(np.log(_sizes(labels)) - np.log(expected)).max(axis=1))
    labels.loc[(labels.status != "no box") & comparable & (size_ratio > MAX_SIZE_RATIO), "status"] = "odd size"
    labels.loc[labels.track_id.isin(excluded_tracks), "status"] = "wrong label"
    labels.loc[~labels.type.isin(CLASSES), "status"] = "unused class"

    missing = labels.x1.isna()
    points = labels.loc[missing, ["x", "y"]].to_numpy()
    labels.loc[missing, CORNERS] = np.hstack([points - expected[missing] / 2, points + expected[missing] / 2])

    unlabelled = unlabelled.assign(status="no label")
    return pd.concat([labels, unlabelled], ignore_index=True).sort_values("frame", kind="stable", ignore_index=True)


def _match(labels: pd.DataFrame, teacher: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Give labels their teacher box, trying confident boxes first; return also the boxes nobody claimed."""
    labels = labels.reset_index(drop=True).assign(status="no box", score=np.nan, detected=None)
    labels[CORNERS] = np.nan
    remaining = teacher
    for lowest, (label_types, teacher_classes) in product((CONFIDENT_SCORE, LOWEST_SCORE), COMPATIBLE):
        usable = (remaining.score >= lowest) & remaining.detected.isin(teacher_classes)
        candidates = remaining[usable].reset_index(drop=True)
        open_labels = labels[(labels.status == "no box") & labels.type.isin(label_types)]
        matched, unclaimed = match_table(open_labels[["frame", "x", "y"]].reset_index(drop=True), candidates)
        rows, boxes = open_labels.index[matched.found], candidates.loc[matched.box[matched.found]]
        for column in [*CORNERS, "score", "detected"]:
            labels.loc[rows, column] = boxes[column].to_numpy()
        labels.loc[rows, "status"] = "train"
        remaining = pd.concat([unclaimed, remaining[~usable]], ignore_index=True)
    return labels, remaining[remaining.score >= LOWEST_SCORE]


def _sizes(boxes: pd.DataFrame) -> np.ndarray:
    return np.column_stack([boxes.x2 - boxes.x1, boxes.y2 - boxes.y1])


def _expected_sizes(labels: pd.DataFrame, boxed: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Return the median size of the nearest boxes of the same class, and whether enough of them are close by."""
    expected = np.full((len(labels), 2), DEFAULT_SIZE)
    comparable = np.zeros(len(labels), dtype=bool)
    # One box per track and place, so a car waiting at a light is not compared mostly with itself.
    places = boxed.assign(column=boxed.x // 20, row=boxed.y // 20).drop_duplicates(["track_id", "column", "row"])
    for kind, rows in labels.groupby("type", observed=True).indices.items():
        same_class = places[places.type == kind]
        if same_class.empty:
            continue
        count = min(NEIGHBOURS, len(same_class))
        tree = cKDTree(same_class[["x", "y"]])
        distances, nearest = tree.query(labels[["x", "y"]].to_numpy()[rows], k=range(1, count + 1))
        expected[rows] = np.median(_sizes(same_class)[nearest], axis=1)
        comparable[rows] = (distances <= NEIGHBOUR_RADIUS).sum(axis=1) >= MIN_NEIGHBOURS
    return expected, comparable


def main() -> None:
    frames = pd.read_parquet(BENCHMARK / "frames.parquet")
    labels = load_labels(LABELS, FPS)
    labels = labels[labels.frame.isin(frames.frame)]
    teacher = pd.read_parquet(BENCHMARK / f"{TEACHER}.parquet")

    objects = build(labels, teacher, load_excluded_tracks())
    OUTPUT.mkdir(parents=True, exist_ok=True)
    save_table(objects, OUTPUT / "objects.parquet")
    print(pd.crosstab(objects.type.astype(object).fillna("(no label)"), objects.status))


if __name__ == "__main__":
    main()
