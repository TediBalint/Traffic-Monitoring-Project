"""Saves the held-out frames as images and runs detectors on them.

Usage: python -m pipeline.heldout <val or test> [run name]
Extracts the frames of both parts, but runs detectors only on the part you name: the two references, and the
fine-tuned network of a training run if given. Results that were saved before are kept, except for a training run.
"""
import sys
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from pipeline.benchmark import BATCH, LABELS, LOWEST_SCORE, MODELS, VIDEO, choose_frames, load_batches, to_table
from pipeline.detect import Detector, YoloxDetector, merge_detections
from pipeline.job import report, save_table
from pipeline.labels import load_labels
from pipeline.split import FPS

OUTPUT = Path("data/heldout") / VIDEO.stem
IMAGES = OUTPUT / "images"
FRAMES = OUTPUT / "frames.parquet"
STEP = round(FPS)  # one frame per second
READERS = 6


def extract_frames() -> None:
    """Save the validation and test frames as JPEG, unless that was done before."""
    if FRAMES.exists():
        return
    IMAGES.mkdir(parents=True, exist_ok=True)
    frames = choose_frames(load_labels(LABELS, FPS), ["val", "test"], STEP)
    saved = 0
    for indices, _ in load_batches(frames.frame.tolist(), IMAGES):
        saved += len(indices)
        report(saved / len(frames))
    if saved != len(frames):
        raise RuntimeError(f"Only {saved} of {len(frames)} frames could be read")
    frames.to_parquet(FRAMES)


def read_image(image_dir: Path, frame: int) -> np.ndarray:
    """Return one saved frame as RGB."""
    return cv2.cvtColor(cv2.imread(str(image_dir / f"{frame:06d}.jpg")), cv2.COLOR_BGR2RGB)


def saved_batches(frames: np.ndarray, batch_size: int = BATCH) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """Yield (frame indices, images) for held-out frames."""
    with ThreadPoolExecutor(READERS) as pool:
        for start in range(0, len(frames), batch_size):
            part = frames[start:start + batch_size]
            yield part, np.stack(list(pool.map(lambda frame: read_image(IMAGES, frame), part)))


def detect_saved(detectors: list[Detector], frames: np.ndarray) -> pd.DataFrame:
    """Run one detector, or two whose results are merged, and return one row per box."""
    tables = []
    for indices, images in saved_batches(frames):
        results = [detector.detect(images, LOWEST_SCORE) for detector in detectors]
        merged = [merge_detections(*pair) for pair in zip(*results)] if len(results) == 2 else results[0]
        tables += [to_table(index, found) for index, found in zip(indices, merged)]
    return pd.concat(tables, ignore_index=True)


def main() -> None:
    split, runs = sys.argv[1], sys.argv[2:]
    extract_frames()
    frames = pd.read_parquet(FRAMES)
    print(frames.groupby("split").regular.agg(["size", "sum"]), flush=True)
    chosen = frames.frame[frames.split == split].to_numpy()

    def save_boxes(name: str, detectors: list[Detector]) -> None:
        save_table(detect_saved(detectors, chosen), OUTPUT / f"{split} {name}.parquet")

    if not (OUTPUT / f"{split} YOLOX-m 640.parquet").exists():
        save_boxes("YOLOX-m 640", [YoloxDetector(MODELS / "yolox_m.pth", 640, tensorrt_batch=BATCH)])
    if not (OUTPUT / f"{split} YOLOX-x both.parquet").exists():
        save_boxes("YOLOX-x both", [YoloxDetector(MODELS / "yolox_x.pth", width, "yolox-x") for width in (1280, 640)])
    for run in runs:
        save_boxes(run, [YoloxDetector(MODELS / f"yolox_m_{run}.pth", 640, tensorrt_batch=BATCH)])


if __name__ == "__main__":
    main()
