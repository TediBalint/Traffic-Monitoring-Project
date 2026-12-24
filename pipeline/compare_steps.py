"""Scores plain ByteTrack and each improvement on the whole video against DataFromSky.

Usage: .venv/bin/python -m pipeline.compare_steps
Writes data/tracks/<video>/steps.csv.
"""
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace

import pandas as pd

from pipeline.benchmark import LABELS
from pipeline.build_tracks import DETECTIONS, IMAGE_SIZE, load_detections
from pipeline.join import join_pieces
from pipeline.labels import load_labels
from pipeline.score_tracks import compare, describe_vehicles
from pipeline.split import FPS
from pipeline.track import PLAIN_BYTETRACK, TrackerSettings, link_boxes
from pipeline.trajectories import POINT_BELOW_CENTRE, finish, to_tracks

WORKERS = 2  # each needs about 2 GB of memory
WELL_FOUND = 0.8  # share of a vehicle's labels that must be found to call it completely tracked

LONG_MEMORY = replace(TrackerSettings(), keep_lost=PLAIN_BYTETRACK.keep_lost)
# Name: tracker settings, whether pieces are joined, whether the point is moved to where DataFromSky puts it.
STEPS = {
    "Plain ByteTrack": (PLAIN_BYTETRACK, False, False),
    "+ DataFromSky's reference point": (PLAIN_BYTETRACK, False, True),
    "+ one track per vehicle": (LONG_MEMORY, False, True),
    "+ joining pieces": (TrackerSettings(), True, True),
}


def score_step(name: str) -> dict[str, float]:
    settings, join, move_point = STEPS[name]
    detections = load_detections()
    tracks = to_tracks(detections, link_boxes(detections, settings))
    del detections
    tracks = finish(join_pieces(tracks, IMAGE_SIZE) if join else tracks)
    if not move_point:
        tracks["y"] -= POINT_BELOW_CENTRE * tracks.h
    labels = load_labels(LABELS, FPS)
    result = compare(labels, tracks)
    vehicles = describe_vehicles(labels, tracks, result.pairs)
    whole = (vehicles.pieces == 1) & (vehicles.found >= WELL_FOUND * vehicles.frames)
    return {"step": name, **result.scores, "one track": whole.mean(), "broken": (vehicles.pieces > 1).mean(),
            "never found": (vehicles.pieces == 0).mean()}


def main() -> None:
    with ProcessPoolExecutor(WORKERS) as pool:
        table = pd.DataFrame(pool.map(score_step, STEPS))
    table.to_csv(DETECTIONS.parent / "steps.csv", index=False)
    print(table.round(4).T.to_string())


if __name__ == "__main__":
    main()
