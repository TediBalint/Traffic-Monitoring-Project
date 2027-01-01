"""Runs the steps of the pipeline one after another as separate programs, and follows their progress."""
import json
import math
import os
import subprocess
import sys
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from threading import Thread

import av

from pipeline.job import DEFAULT_RUN, PROGRESS_MARK

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
MODEL_PREFIX = "yolox_m_"
KNOWN_VIDEOS = DATA / "videos.json"


class JobError(Exception):
    """Something the user can fix; the message is shown as it is."""


@dataclass(frozen=True)
class Video:
    path: Path
    width: int
    height: int
    fps: float
    frames: int


@dataclass(frozen=True)
class Step:
    text: str
    command: list[str]  # module of the pipeline, and its arguments
    until: int  # percent of the whole job that is done after this step


@dataclass(frozen=True)
class Job:
    steps: list[Step]
    settings: dict[str, str]
    log: Path
    result: str


def inspect_video(path: Path) -> Video:
    """Read the size, speed and length of a video, and check that the detector can handle it."""
    try:
        with av.open(str(path)) as container:
            stream = container.streams.video[0]
            width, height, rate = stream.codec_context.width, stream.codec_context.height, stream.average_rate
            if stream.duration:
                seconds = float(stream.duration * stream.time_base)
            else:
                seconds = (container.duration or 0) / av.time_base
    except (av.FFmpegError, OSError, IndexError) as error:
        raise JobError(f"{path.name} cannot be read as a video.") from error
    if not rate or not seconds:
        raise JobError(f"The length or frame rate of {path.name} is unknown.")
    # The saved TensorRT networks have a fixed input shape, in blocks of 32 pixels: that of a 16:9 image.
    if [math.ceil(height * side / width / 32) for side in (640, 1280)] != [12, 23]:
        raise JobError(f"Only 16:9 videos are supported; this one is {width}x{height}.")
    return Video(path, width, height, float(rate), math.ceil(seconds * rate))


def list_models() -> list[str]:
    """Return the training runs that have a detector, the default one first."""
    runs = [path.stem.removeprefix(MODEL_PREFIX) for path in (DATA / "models").glob(f"{MODEL_PREFIX}*.pth")]
    return sorted((run for run in runs if not run.endswith("_last")), key=lambda run: (run != DEFAULT_RUN, run))


def remember(kind: str, video: Path, file: Path) -> None:
    """Refuse a different file under a known video name: results are saved by name, so two videos would be mixed up."""
    known = json.loads(KNOWN_VIDEOS.read_text()) if KNOWN_VIDEOS.exists() else {}
    size = file.stat().st_size
    if known.setdefault(video.stem, {}).setdefault(kind, size) != size:
        raise JobError(f"There are already results for a video named {video.stem}, made with a different {kind} file. "
                       "Rename the video to start fresh.")
    KNOWN_VIDEOS.write_text(json.dumps(known, indent=2))


def _settings(video: Video) -> dict[str, str]:
    return {"TRAFFIC_VIDEO": str(video.path), "TRAFFIC_FPS": repr(video.fps), "TRAFFIC_FRAMES": str(video.frames),
            "TRAFFIC_WIDTH": str(video.width), "TRAFFIC_HEIGHT": str(video.height)}


def process_job(path: Path, run: str) -> Job:
    """Find and track the vehicles of a video with the detector of a training run."""
    video = inspect_video(path)
    remember("video", path, path)
    folder = path.stem if run == DEFAULT_RUN else f"{path.stem} ({run})"  # as in pipeline.job
    steps = [Step("Finding vehicles", ["pipeline.detect_video"], 88),
             Step("Building trajectories", ["pipeline.build_tracks"], 100)]
    return Job(steps, {**_settings(video), "TRAFFIC_RUN": run}, DATA / "logs" / f"{path.stem} process.log",
               f"Saved as data/tracks/{folder}/trajectories.parquet. Open it in frontend/traffic-viewer.html.")


def finetune_job(path: Path, labels: Path) -> Job:
    """Fine-tune the detector on a video with DataFromSky trajectories. The training run is named after the video."""
    video, run = inspect_video(path), path.stem
    if run == DEFAULT_RUN or run.endswith("_last"):
        raise JobError(f"A video named {run} would overwrite another detector. Rename it first.")
    with open(labels, encoding="utf-8-sig", errors="replace") as file:
        if not file.readline().startswith("Track ID;"):
            raise JobError(f"{labels.name} is not a DataFromSky trajectories file.")
    remember("video", path, path)
    remember("trajectories", path, labels)
    steps = [Step("Training", ["pipeline.train", run], 100)]
    if not (DATA / "training" / run / "objects.parquet").exists():
        steps.insert(0, Step("Building the training set", ["pipeline.dataset"], 11))
    # This step keeps what it saved before, so it is quick the second time.
    steps.insert(-1, Step("Preparing validation", ["pipeline.heldout", "val"], 14))
    if not (DATA / "benchmark" / run / "YOLOX-x both.parquet").exists():
        steps.insert(0, Step("Finding vehicles to learn from", ["pipeline.benchmark", "YOLOX-x"], 10))
    return Job(steps, {**_settings(video), "TRAFFIC_LABELS": str(labels)}, DATA / "logs" / f"{run} finetune.log",
               f"The new detector is called {run}. Choose it under Process video to use it.")


class Runner:
    """Runs a job in the background. `on_progress` and `on_end` are called from another thread."""

    def __init__(self, job: Job, on_progress: Callable[[int, str], None], on_end: Callable[[str | None], None]):
        """`on_end` gets None when all went well, and otherwise what went wrong."""
        self.job, self.on_progress, self.on_end = job, on_progress, on_end
        self.stopped = False
        self.process: subprocess.Popen | None = None
        Thread(target=self._run, daemon=True).start()

    def stop(self) -> None:
        self.stopped = True
        if self.process:
            self.process.terminate()

    def _run(self) -> None:
        try:
            self.on_end(self._run_steps())
        except Exception as error:
            self.stop()
            self.on_end(str(error))

    def _run_steps(self) -> str | None:
        self.job.log.parent.mkdir(parents=True, exist_ok=True)
        environment = {**os.environ, **self.job.settings, "TRAFFIC_PROGRESS": "1", "PYTHONUNBUFFERED": "1"}
        start = 0
        with open(self.job.log, "w") as log:
            for step in self.job.steps:
                self.on_progress(start, step.text)
                last_line = ""
                self.process = subprocess.Popen([sys.executable, "-m", *step.command], cwd=ROOT, env=environment, text=True,
                                                errors="replace", stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
                if self.stopped:  # pressed just before the program started
                    self.process.terminate()
                for line in self.process.stdout:
                    if line.startswith(PROGRESS_MARK):
                        share = int(line.removeprefix(PROGRESS_MARK)) / 100
                        self.on_progress(int(start + share * (step.until - start)), step.text)
                    else:
                        log.write(line)
                        log.flush()
                        last_line = line.strip() or last_line
                code = self.process.wait()
                if self.stopped:
                    return "Stopped. Start it again to continue."
                if code < 0:  # a signal, usually because the system ran out of memory
                    last_line = "The system ended this step, probably because the computer had too little free memory."
                if code:
                    return self._explain(last_line)
                start = step.until
        return None

    def _explain(self, last_line: str) -> str:
        if "out of memory" in last_line.lower():
            last_line = "The graphics card has too little free memory. Close other programs that use it and try again."
        return f"{last_line.removeprefix('RuntimeError: ')}\nFull log: {self.job.log.relative_to(ROOT)}"
