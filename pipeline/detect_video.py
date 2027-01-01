"""Runs the fine-tuned detector on every frame of a video and saves the boxes, so tracking can be tested without it.

Usage: python -m pipeline.detect_video
Works in parts of ten minutes. Finished parts are kept, so a stopped run continues where it was.
"""
import json
import time

import numpy as np
import pandas as pd

from pipeline.decode import read_batches
from pipeline.detect import YoloxDetector
from pipeline.job import FPS, FRAMES, TRACKS, VIDEO, WEIGHTS, report, save_table

OUTPUT = TRACKS / "detections"
PART = round(600 * FPS)
BATCH = 16
LOWEST_SCORE = 0.05


def detect_part(detector: YoloxDetector, start: int) -> tuple[pd.DataFrame, dict[str, float]]:
    """Return the boxes of one part of the video, and how long decoding and detecting kept us waiting."""
    boxes, scores, classes, frames = [], [], [], []
    began = last = time.perf_counter()
    waiting = detecting = 0.0
    count = 0
    for indices, images in read_batches(str(VIDEO), start, PART, BATCH):
        now = time.perf_counter()
        waiting += now - last
        for index, found in zip(indices, detector.detect(images, LOWEST_SCORE)):
            boxes.append(found.boxes)
            scores.append(found.scores)
            classes.append(found.classes)
            frames.append(np.full(len(found.scores), index))
        last = time.perf_counter()
        detecting += last - now
        count += len(indices)
        report(indices[-1] / FRAMES)
    if not count:
        return pd.DataFrame(), {}
    table = pd.DataFrame(np.concatenate(boxes).astype(np.float32), columns=["x1", "y1", "x2", "y2"])
    table = table.assign(score=np.concatenate(scores).astype(np.float32), frame=np.concatenate(frames).astype(np.int32),
                         detected=pd.Categorical(np.concatenate(classes), categories=list(detector.classes.values())))
    return table, {"frames": count, "waiting for video": waiting, "detecting": detecting, "total": last - began}


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    detector = YoloxDetector(WEIGHTS, 640, tensorrt_batch=BATCH)
    for _ in range(20):
        detector.detect(np.zeros((BATCH, 720, 1280, 3), dtype=np.uint8), LOWEST_SCORE)
    for start in range(0, FRAMES, PART):
        path = OUTPUT / f"{start:07d}.parquet"
        if path.exists() and path.stat().st_mtime > WEIGHTS.stat().st_mtime:
            continue
        table, seconds = detect_part(detector, start)
        if not seconds:
            break
        (OUTPUT / f"{start:07d}.json").write_text(json.dumps(seconds))
        save_table(table, path)
        print(f"{start / FPS / 60:.0f} min: {seconds['frames'] / seconds['total']:.0f} fps, {len(table)} boxes", flush=True)


if __name__ == "__main__":
    main()
