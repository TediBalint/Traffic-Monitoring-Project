"""Turns the saved boxes of a whole video into trajectories, and measures how long each step takes.

Usage: python -m pipeline.build_tracks
Needs the boxes from pipeline.detect_video. Writes data/tracks/<video>/trajectories.parquet, one row per vehicle and
frame, and timing.json.
"""
import json
import time
from pathlib import Path

import pandas as pd

from pipeline.detect_video import OUTPUT as DETECTIONS
from pipeline.export import save_tracking_log
from pipeline.join import join_pieces
from pipeline.split import FPS
from pipeline.track import link_boxes
from pipeline.trajectories import finish, to_tracks

IMAGE_SIZE = (1280, 720)


def load_detections(folder: Path = DETECTIONS) -> pd.DataFrame:
    return pd.concat([pd.read_parquet(path) for path in sorted(folder.glob("*.parquet"))], ignore_index=True)


def main() -> None:
    marks = [time.perf_counter()]
    detections = load_detections()
    marks.append(time.perf_counter())
    track_ids = link_boxes(detections)
    marks.append(time.perf_counter())
    pieces = to_tracks(detections, track_ids)
    joined = join_pieces(pieces, IMAGE_SIZE)
    marks.append(time.perf_counter())
    trajectories = finish(joined)
    marks.append(time.perf_counter())
    save_tracking_log(trajectories, DETECTIONS.parent / "trajectories.parquet", IMAGE_SIZE, FPS)
    marks.append(time.perf_counter())

    steps = ["reading boxes", "tracking", "joining pieces", "filtering, classes and gaps", "saving"]
    seconds = {step: end - start for step, start, end in zip(steps, marks, marks[1:])}
    (DETECTIONS.parent / "timing.json").write_text(json.dumps(seconds, indent=2))
    print(f"{trajectories.track_id.nunique()} vehicles, {len(trajectories)} positions, {trajectories.estimated.mean():.1%} estimated")
    print(json.dumps(seconds, indent=2))


if __name__ == "__main__":
    main()
