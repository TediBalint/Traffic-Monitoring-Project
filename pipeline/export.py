"""Saves trajectories as a tracking log: one Parquet file with everything the viewer in frontend/ needs."""
import json
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from pipeline.trajectories import POINT_BELOW_CENTRE


def save_tracking_log(trajectories: pd.DataFrame, path: Path, image_size: tuple[int, int], fps: float) -> None:
    """Write one row per vehicle and frame, plus a description of the video under the metadata key `tracking_log`.

    x and y are DataFromSky's reference point; the middle of the box is `point_below_centre` box heights above it.
    """
    about = {"width": image_size[0], "height": image_size[1], "fps": fps, "point_below_centre": POINT_BELOW_CENTRE}
    table = pa.Table.from_pandas(trajectories, preserve_index=False)
    pq.write_table(table.replace_schema_metadata({**table.schema.metadata, "tracking_log": json.dumps(about)}), path)
