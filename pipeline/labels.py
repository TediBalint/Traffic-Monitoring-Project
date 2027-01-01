"""Reads DataFromSky trajectory exports."""
from pathlib import Path

import numpy as np
import pandas as pd

from pipeline.job import save_table

METADATA_FIELDS = 10
FIELDS_PER_POINT = 5  # x, y, speed, acceleration, time


def load_labels(csv_path: Path, fps: float) -> pd.DataFrame:
    """Return one row per labelled object per frame: track_id, type, frame, x, y."""
    # Not just .parquet: that is what our own tracking log is called, and frame numbers depend on the frame rate.
    cache_path = csv_path.with_name(f"{csv_path.stem} labels {fps:g} fps.parquet")
    if cache_path.exists() and cache_path.stat().st_mtime > csv_path.stat().st_mtime:
        return pd.read_parquet(cache_path)

    labels = _parse_csv(csv_path, fps)
    save_table(labels, cache_path)
    return labels


def _parse_csv(csv_path: Path, fps: float) -> pd.DataFrame:
    track_ids, types, tracks = [], [], []
    with open(csv_path) as file:
        next(file)  # header
        for line in file:
            # Keep empty fields: dropping them would shift every later column.
            fields = [field.strip() for field in line.rstrip("\r\n").split(";")]
            if fields[-1] == "":  # rows end with a trailing separator
                fields.pop()
            track_ids.append(int(fields[0]))
            types.append(fields[1])
            tracks.append(np.array(fields[METADATA_FIELDS:], dtype=float).reshape(-1, FIELDS_PER_POINT))

    lengths = [len(track) for track in tracks]
    points = np.concatenate(tracks)
    return pd.DataFrame({
        "track_id": np.repeat(track_ids, lengths),
        "type": pd.Categorical(np.repeat(types, lengths)),
        "frame": np.rint(points[:, 4] * fps).astype(int),
        "x": points[:, 0],
        "y": points[:, 1],
    })
