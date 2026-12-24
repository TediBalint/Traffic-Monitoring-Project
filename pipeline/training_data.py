"""Feeds training images, boxes and ignore areas to the detector, with random changes made on the GPU."""
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from queue import Queue
from threading import Thread

import cv2
import numpy as np
import pandas as pd
import torch
from torch.nn.functional import interpolate

from pipeline.dataset import CLASSES, CORNERS
from pipeline.detect import PADDING_VALUE

INPUT_WIDTH, INPUT_HEIGHT = 640, 384  # what a 1280x720 frame becomes at detection time, including padding
READERS = 6
WAITING_BATCHES = 3

ZOOM = (0.8, 1.3)
BRIGHTNESS, CONTRAST, SATURATION = 25.0, 0.3, 0.4  # largest random change; brightness in grey levels
MIN_VISIBLE = 0.3  # objects cut off further than this by the shift are ignored
MIN_SIDE = 3.0  # pixels at network input

COMMON_SHARE = 0.2  # classes in fewer frames than this are shown more often
MAX_REPEAT = 4.0
FRAMES_PER_TRACK = 15  # a vehicle seen in more frames than this gets proportionally less repetition


@dataclass
class Targets:
    """Per image: objects as (class, centre x, centre y, width, height) and ignore areas as corners."""
    objects: list[torch.Tensor]
    ignored: list[torch.Tensor]


def repeat_factors(objects: pd.DataFrame) -> pd.Series:
    """How often to show each frame per epoch, so rare classes are seen more without a few vehicles dominating."""
    train = objects[objects.status == "train"]
    share = train.groupby("type").frame.nunique() / objects.frame.nunique()
    class_repeat = np.sqrt(COMMON_SHARE / share).clip(1, MAX_REPEAT)
    track_frames = train.groupby("track_id").frame.transform("nunique")
    repeat = 1 + (train.type.map(class_repeat) - 1) * (FRAMES_PER_TRACK / track_frames).clip(upper=1)
    return repeat.groupby(train.frame).max().reindex(np.sort(objects.frame.unique()), fill_value=1.0)


class TrainingData:
    def __init__(self, objects: pd.DataFrame, image_dir: Path, batch_size: int, augment: bool = True, seed: int = 0):
        objects = objects.assign(type=objects.type.astype(object))
        self.image_dir, self.batch_size, self.augment = image_dir, batch_size, augment
        self.repeat = repeat_factors(objects) if augment else pd.Series(1.0, index=np.sort(objects.frame.unique()))
        self.random = np.random.default_rng(seed)
        class_ids = objects.type.map({name: i for i, name in enumerate(CLASSES)})
        # Class -1 marks an ignore area.
        rows = np.column_stack([np.where(objects.status == "train", class_ids, -1), objects[CORNERS]]).astype(np.float32)
        self.rows = {frame: rows[index] for frame, index in objects.groupby("frame").indices.items()}

    def __len__(self) -> int:
        return int(self.repeat.sum()) // self.batch_size

    def epoch(self) -> Iterator[tuple[torch.Tensor, Targets]]:
        """Yield batches of network inputs and targets on the GPU, in random order."""
        # A factor of 1.4 means shown once, plus a 40% chance of a second time.
        times = np.floor(self.repeat + self.random.random(len(self.repeat))).astype(int)
        frames = self.random.permutation(np.repeat(self.repeat.index.to_numpy(), times))
        frames = frames[:len(self) * self.batch_size]
        queue: Queue = Queue(maxsize=WAITING_BATCHES)

        def read() -> None:
            try:
                with ThreadPoolExecutor(READERS) as pool:
                    for start in range(0, len(frames), self.batch_size):
                        part = frames[start:start + self.batch_size]
                        images = np.stack(list(pool.map(self._read_image, part)))
                        queue.put((torch.from_numpy(images).pin_memory(), [self.rows[frame] for frame in part]))
                queue.put(None)
            except Exception as error:
                queue.put(error)

        Thread(target=read, daemon=True).start()
        while (item := queue.get()) is not None:
            if isinstance(item, Exception):
                raise item
            yield self._to_batch(*item)

    def _read_image(self, frame: int) -> np.ndarray:
        return cv2.imread(str(self.image_dir / f"{frame:06d}.jpg"))  # BGR, which YOLOX expects

    def _to_batch(self, images: torch.Tensor, rows: list[np.ndarray]) -> tuple[torch.Tensor, Targets]:
        images = images.cuda(non_blocking=True).permute(0, 3, 1, 2)
        batch = torch.full((len(images), 3, INPUT_HEIGHT, INPUT_WIDTH), float(PADDING_VALUE), device="cuda")
        targets = Targets([], [])
        for i, image in enumerate(images):
            corners = rows[i][:, 1:].copy()
            corners = self._place(image, corners, batch[i])
            objects, ignored = self._split(rows[i][:, 0], corners)
            targets.objects.append(torch.from_numpy(objects).cuda(non_blocking=True))
            targets.ignored.append(torch.from_numpy(ignored).cuda(non_blocking=True))
        return batch, targets

    def _place(self, image: torch.Tensor, corners: np.ndarray, canvas: torch.Tensor) -> np.ndarray:
        """Draw the image on the canvas, randomly changed if wanted, and return the corners moved along with it."""
        source_height, source_width = image.shape[1:]
        zoom = np.exp(self.random.uniform(*np.log(ZOOM))) if self.augment else 1.0
        width = round(INPUT_WIDTH * zoom)
        height = round(source_height * width / source_width)
        image = interpolate(image[None].float(), size=(height, width), mode="bilinear", antialias=True)[0]
        corners = corners * np.float32([width / source_width, height / source_height] * 2)
        left = top = 0
        if self.augment:
            image = self._recolor(image)
            if self.random.random() < 0.5:
                image = image.flip(2)
                corners = np.stack([width - corners[:, 2], corners[:, 1], width - corners[:, 0], corners[:, 3]], axis=1)
            left, top = (int(self.random.integers(min(0, room), max(0, room) + 1))
                         for room in (INPUT_WIDTH - width, INPUT_HEIGHT - height))
        x, y = max(left, 0), max(top, 0)
        visible = image[:, y - top:INPUT_HEIGHT - top, x - left:INPUT_WIDTH - left]
        canvas[:, y:y + visible.shape[1], x:x + visible.shape[2]] = visible
        return corners + np.float32([left, top] * 2)

    def _recolor(self, image: torch.Tensor) -> torch.Tensor:
        contrast, saturation = 1 + self.random.uniform(-1, 1, 2) * (CONTRAST, SATURATION)
        grey = image.mean(dim=0, keepdim=True)
        image = grey + (image - grey) * saturation
        mean = image.mean()
        return ((image - mean) * contrast + mean + self.random.uniform(-BRIGHTNESS, BRIGHTNESS)).clamp(0, 255)

    @staticmethod
    def _split(classes: np.ndarray, corners: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Cut boxes at the canvas border, and separate objects from ignore areas."""
        clipped = corners.clip(0, [INPUT_WIDTH, INPUT_HEIGHT] * 2).astype(np.float32)
        sides, full_sides = clipped[:, 2:] - clipped[:, :2], corners[:, 2:] - corners[:, :2]
        inside = (sides > 0).all(axis=1)
        usable = inside & (classes >= 0) & (sides.min(axis=1) >= MIN_SIDE) & \
            (sides.prod(axis=1) >= MIN_VISIBLE * full_sides.prod(axis=1))
        centers = (clipped[:, :2] + clipped[:, 2:]) / 2
        return np.column_stack([classes, centers, sides])[usable].astype(np.float32), clipped[inside & ~usable]
