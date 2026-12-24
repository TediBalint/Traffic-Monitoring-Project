"""Reads frames from video files."""
from collections.abc import Iterator
from itertools import islice
from queue import Queue
from threading import Thread

import av
import numpy as np

PREFETCHED_BATCHES = 4


def read_frames(video_path: str, start_frame: int, count: int, step: int = 1) -> Iterator[tuple[int, np.ndarray]]:
    """Yield (frame index, RGB image) for `count` frames, taking every `step`-th one."""
    with av.open(video_path) as container:
        stream = container.streams.video[0]
        stream.thread_type = "AUTO"
        fps = float(stream.average_rate)
        # The first frame is not always at time 0, so indices are counted from its real timestamp.
        first_pts = next(container.decode(stream)).pts

        container.seek(first_pts + int(start_frame / fps / stream.time_base), stream=stream)
        wanted = range(start_frame, start_frame + count * step, step)
        for frame in container.decode(stream):
            index = round(float((frame.pts - first_pts) * stream.time_base) * fps)
            if index >= wanted.stop:
                return
            if index in wanted:
                yield index, frame.to_ndarray(format="rgb24")


def read_batches(video_path: str, start_frame: int, count: int, batch_size: int) -> Iterator[tuple[list[int], np.ndarray]]:
    """Yield (frame indices, stacked images), decoding on a second thread so the GPU does not wait."""
    batches: Queue = Queue(maxsize=PREFETCHED_BATCHES)

    def decode() -> None:
        try:
            frames = read_frames(video_path, start_frame, count)
            while batch := list(islice(frames, batch_size)):
                indices, images = zip(*batch)
                batches.put((list(indices), np.stack(images)))
            batches.put(None)
        except Exception as error:
            batches.put(error)

    Thread(target=decode, daemon=True).start()
    while (batch := batches.get()) is not None:
        if isinstance(batch, Exception):
            raise batch
        yield batch


def read_selected(video_path: str, frame_indices: list[int]) -> Iterator[tuple[int, np.ndarray]]:
    """Yield (frame index, RGB image) for scattered frames in ascending order, seeking to each one."""
    with av.open(video_path) as container:
        stream = container.streams.video[0]
        stream.codec_context.thread_count = 1  # callers read several parts in parallel instead
        fps = float(stream.average_rate)
        first_pts = next(container.decode(stream)).pts
        for wanted in frame_indices:
            container.seek(first_pts + int(wanted / fps / stream.time_base), stream=stream)
            for frame in container.decode(stream):
                index = round(float((frame.pts - first_pts) * stream.time_base) * fps)
                if index >= wanted:
                    if index == wanted:
                        yield index, frame.to_ndarray(format="rgb24")
                    break
