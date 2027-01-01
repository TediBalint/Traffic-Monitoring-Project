"""Runs pretrained detectors on the training part of a video and saves boxes, images and timings.

Usage: python -m pipeline.benchmark [model ...]
Models are YOLOX-x (the teacher for fine-tuning), YOLOX-m and YOLOv9-m; all of them if none is named.
"""
import json
import sys
import time
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path
from queue import Queue

import cv2
import numpy as np
import pandas as pd

from pipeline.decode import read_selected
from pipeline.detect import Detector, Yolov9Detector, YoloxDetector, merge_detections
from pipeline.detections import Detections
from pipeline.job import FRAMES, LABELS, VIDEO, report, save_table
from pipeline.labels import load_labels
from pipeline.split import FPS, split_of

MODELS = Path("data/models")
OUTPUT = Path("data/benchmark") / VIDEO.stem
IMAGES = OUTPUT / "images"

REGULAR_STEP = round(2 * FPS)
RARE_CLASSES = ["Light Truck", "Bus", "Heavy Vehicle", "Pedestrian", "Motorcycle", "Bicycle", "Animal"]
TRACK_POINTS = [0.1, 0.3, 0.5, 0.7, 0.9]  # where along a rare track to take a frame
LOWEST_SCORE = 0.05
BATCH = 16
READERS = 6
JPEG_QUALITY = 95


def load_detectors(models: list[str]) -> dict[str, tuple[Detector, int]]:
    """Return the detectors of these models with their batch sizes, using TensorRT where we have it."""
    def yolox(size: str, width: int, batch: int) -> tuple[Detector, int]:
        return YoloxDetector(MODELS / f"yolox_{size}.pth", width, f"yolox-{size}", tensorrt_batch=batch), batch

    def yolov9(width: int, batch: int) -> tuple[Detector, int]:
        return Yolov9Detector(MODELS / "yolov9_m.pt", width), batch

    create = {"YOLOX-x": partial(yolox, "x"), "YOLOX-m": partial(yolox, "m"), "YOLOv9-m": yolov9}
    return {f"{model} {width}": create[model](width, batch) for model in models for width, batch in ((1280, 8), (640, 16))}


def choose_frames(labels: pd.DataFrame, splits: list[str], step: int) -> pd.DataFrame:
    """Pick frames from the given splits: one every `step`, plus several along every rare-class track."""
    regular = np.arange(0, labels.frame.max() + 1, step)
    rare = labels[labels.type.isin(RARE_CLASSES)].groupby("track_id").frame.agg(["min", "max"])
    along_tracks = [(rare["min"] + point * (rare["max"] - rare["min"])).round().astype(int) for point in TRACK_POINTS]
    frames = pd.DataFrame({"frame": np.unique(np.concatenate([regular, *along_tracks]))})
    frames = frames[frames.frame < FRAMES - FPS]  # labels can cover more than the video, whose length is an estimate
    frames["regular"] = frames.frame.isin(regular)
    frames["split"] = split_of(frames.frame.to_numpy())
    return frames[frames.split.isin(splits)].reset_index(drop=True)


def load_batches(frame_indices: list[int], image_dir: Path) -> Iterator[tuple[list[int], np.ndarray]]:
    """Read frames on several threads, save each as JPEG, and yield batches in no particular order."""
    queue: Queue = Queue(maxsize=4 * BATCH)

    def read(part: list[int]) -> None:
        for index, image in read_selected(str(VIDEO), part):
            path = str(image_dir / f"{index:06d}.jpg")
            cv2.imwrite(path, cv2.cvtColor(image, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
            queue.put((index, image))

    with ThreadPoolExecutor(READERS + 1) as pool:
        readers = [pool.submit(read, part.tolist()) for part in np.array_split(frame_indices, READERS)]

        def finish() -> None:
            try:
                for reader in readers:
                    reader.result()
            finally:
                queue.put(None)

        finished, batch = pool.submit(finish), []
        while (item := queue.get()) is not None:
            batch.append(item)
            if len(batch) == BATCH:
                yield [index for index, _ in batch], np.stack([image for _, image in batch])
                batch = []
        finished.result()  # re-raises any reading error
        if batch:
            yield [index for index, _ in batch], np.stack([image for _, image in batch])


def to_table(frame: int, found: Detections) -> pd.DataFrame:
    table = pd.DataFrame(found.boxes, columns=["x1", "y1", "x2", "y2"])
    return table.assign(score=found.scores, detected=found.classes, frame=frame)


def main() -> None:
    models = sys.argv[1:] or ["YOLOX-x", "YOLOX-m", "YOLOv9-m"]
    merged_models = [model for model in models if model.startswith("YOLOX")]
    image_dir = IMAGES
    image_dir.mkdir(parents=True, exist_ok=True)
    frames = choose_frames(load_labels(LABELS, FPS), ["train"], REGULAR_STEP)
    frames.to_parquet(OUTPUT / "frames.parquet")
    print(f"{len(frames)} frames, {frames.regular.sum()} of them regular", flush=True)

    detectors = load_detectors(models)
    warm_up = np.zeros((BATCH, 720, 1280, 3), dtype=np.uint8)
    for detector, batch_size in detectors.values():
        for _ in range(3):
            detector.detect(warm_up[:batch_size], LOWEST_SCORE)

    seconds = dict.fromkeys([*detectors, *(f"{model} both" for model in merged_models)], 0.0)
    tables: dict[str, list[pd.DataFrame]] = {name: [] for name in seconds}
    began, done, read = time.perf_counter(), 0, []
    for indices, images in load_batches(frames.frame.tolist(), image_dir):
        found = {}
        for name, (detector, batch_size) in detectors.items():
            start = time.perf_counter()
            found[name] = [d for i in range(0, len(images), batch_size)
                           for d in detector.detect(images[i:i + batch_size], LOWEST_SCORE)]
            seconds[name] += time.perf_counter() - start
        for model in merged_models:
            start = time.perf_counter()
            pairs = zip(found[f"{model} 1280"], found[f"{model} 640"])
            found[f"{model} both"] = [merge_detections(large, small) for large, small in pairs]
            seconds[f"{model} both"] += time.perf_counter() - start
        for name, results in found.items():
            tables[name] += [to_table(index, result) for index, result in zip(indices, results)]
        done += len(indices)
        read += indices
        report(done / len(frames))
        if done % (100 * BATCH) == 0:
            print(f"{done} frames, {time.perf_counter() - began:.0f} s", flush=True)

    if done < len(frames):  # training must not ask for frames that could not be read
        print(f"{len(frames) - done} frames could not be read and are left out", flush=True)
        frames[frames.frame.isin(read)].reset_index(drop=True).to_parquet(OUTPUT / "frames.parquet")
    for model in merged_models:  # merging also needs both runs
        seconds[f"{model} both"] += seconds[f"{model} 1280"] + seconds[f"{model} 640"]
    for name, parts in tables.items():
        save_table(pd.concat(parts, ignore_index=True), OUTPUT / f"{name}.parquet")
    timing = {"frames": done, "total_seconds": time.perf_counter() - began, "model_seconds": seconds}
    (OUTPUT / "timing.json").write_text(json.dumps(timing, indent=2))
    print(json.dumps(timing, indent=2))


if __name__ == "__main__":
    main()
