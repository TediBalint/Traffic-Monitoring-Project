"""The result of running a detector on one image."""
from dataclasses import dataclass

import numpy as np


@dataclass
class Detections:
    boxes: np.ndarray  # (n, 4) as x1, y1, x2, y2 in image pixels
    scores: np.ndarray  # (n,)
    classes: np.ndarray  # (n,) class names
