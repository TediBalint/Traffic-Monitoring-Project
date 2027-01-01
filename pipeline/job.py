"""What the pipeline works on, and how it reports progress.

Everything defaults to the sample video. The launcher sets environment variables to run the same code on another one.
"""
import os
from pathlib import Path

import pandas as pd

VIDEO = Path(os.environ.get("TRAFFIC_VIDEO", "data/2023-05-12-Tesco-83.mov"))
LABELS = Path(os.environ.get("TRAFFIC_LABELS", "data/trajectories.csv"))
FPS = float(os.environ.get("TRAFFIC_FPS", 30))
FPS = int(FPS) if FPS.is_integer() else FPS
FRAMES = int(os.environ.get("TRAFFIC_FRAMES", 6 * 3600 * FPS + 60 * FPS))  # may be a little more than the video has
IMAGE_SIZE = (int(os.environ.get("TRAFFIC_WIDTH", 1280)), int(os.environ.get("TRAFFIC_HEIGHT", 720)))

DEFAULT_RUN = "finetuned"
RUN = os.environ.get("TRAFFIC_RUN", DEFAULT_RUN)  # the training run whose detector finds the vehicles
WEIGHTS = Path("data/models") / f"yolox_m_{RUN}.pth"
# Every detector gets its own results, so saved boxes of one are never continued with another.
TRACKS = Path("data/tracks") / (VIDEO.stem if RUN == DEFAULT_RUN else f"{VIDEO.stem} ({RUN})")

PROGRESS_MARK = "@progress "
_reporting = "TRAFFIC_PROGRESS" in os.environ
_last_percent = -1


def report(share: float) -> None:
    """Tell the launcher how much of the current step is done, from 0 to 1. Does nothing when run by hand."""
    global _last_percent
    percent = max(0, min(100, int(share * 100)))
    if _reporting and percent != _last_percent:
        _last_percent = percent
        print(f"{PROGRESS_MARK}{percent}", flush=True)


def save_table(table: pd.DataFrame, path: Path) -> None:
    """Save a table under a second name first, so a stop halfway leaves no damaged file behind."""
    unfinished = path.with_suffix(".tmp")
    table.to_parquet(unfinished)
    unfinished.replace(path)
