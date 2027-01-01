"""Fine-tunes YOLOX-m at 640 px on the training set, scoring every epoch on validation.

Usage: python -m pipeline.train <run name>
Writes data/models/yolox_m_<run name>.pth (best epoch) and data/training/<video>/<run name>.csv (scores per epoch).
A run that was stopped continues after its last finished epoch when started again with the same name.
"""
import math
import sys
import time
import warnings
from pathlib import Path

import pandas as pd
import torch
from torch import nn
from yolox.utils import ModelEMA

from pipeline.benchmark import IMAGES as TRAINING_IMAGES
from pipeline.benchmark import LABELS, MODELS
from pipeline.dataset import CLASSES, build, load_excluded_tracks
from pipeline.dataset import OUTPUT as TRAINING_SET
from pipeline.detect import YoloxDetector
from pipeline.evaluate import average_precision, score_detections
from pipeline.heldout import FRAMES, detect_saved
from pipeline.heldout import OUTPUT as HELDOUT
from pipeline.job import report
from pipeline.labels import load_labels
from pipeline.split import FPS
from pipeline.student import create_student
from pipeline.training_data import INPUT_WIDTH, TrainingData

EPOCHS = 20
BATCH = 32
LEARNING_RATE = 0.002
FINAL_LEARNING_RATE = 0.05  # as a share of the highest
WARM_UP_EPOCHS = 1
WEIGHT_DECAY = 5e-4
AVERAGING = 0.999  # how slowly the averaged weights follow the trained ones
MAX_GRADIENT = 35.0
MIN_VEHICLES = 5  # classes with fewer validation vehicles are reported, but do not decide which epoch is best
LOSSES = ["loss", "box", "objectness", "class", "raw box"]


class Validation:
    """Scores a saved network on the validation frames."""

    def __init__(self) -> None:
        frames = pd.read_parquet(FRAMES)
        self.frames = frames.frame[frames.split == "val"].to_numpy()
        labels = load_labels(LABELS, FPS)
        labels = labels[labels.frame.isin(self.frames)].sort_values("frame", ignore_index=True)
        teacher = pd.read_parquet(HELDOUT / "val YOLOX-x both.parquet")
        objects = build(labels, teacher, load_excluded_tracks())
        not_an_object = objects.status.isin(["no label", "wrong label", "unused class"])
        self.ignored, self.labels = objects[not_an_object], objects[~not_an_object].reset_index(drop=True)
        vehicles = self.labels.groupby("type", observed=True).track_id.nunique()
        self.deciding = [name for name in CLASSES if vehicles.get(name, 0) >= MIN_VEHICLES]
        if not self.deciding:
            raise RuntimeError("Too few labelled vehicles in the validation part of this video to fine-tune on it")

    def score(self, weights: Path) -> dict[str, float]:
        """Return the average precision per class, and their mean over the classes with enough vehicles."""
        boxes = detect_saved([YoloxDetector(weights, INPUT_WIDTH)], self.frames)
        scored = score_detections(self.labels, boxes, self.ignored)
        precision = {name: average_precision(self.labels, scored, name) for name in CLASSES}
        return {"mean AP": sum(precision[name] for name in self.deciding) / len(self.deciding), **precision}


def create_optimizer(network: nn.Module) -> torch.optim.Optimizer:
    """SGD as YOLOX uses it: weight decay on convolution weights only."""
    decayed = [p for p in network.parameters() if p.ndim > 1]
    others = [p for p in network.parameters() if p.ndim <= 1]
    return torch.optim.SGD([{"params": decayed, "weight_decay": WEIGHT_DECAY}, {"params": others}],
                           lr=LEARNING_RATE, momentum=0.9, nesterov=True)


def learning_rate(progress: float) -> float:
    """Share of the highest learning rate after `progress` epochs: a short warm-up, then a cosine down."""
    if progress < WARM_UP_EPOCHS:
        return (progress / WARM_UP_EPOCHS) ** 2
    remaining = 0.5 * (1 + math.cos(math.pi * (progress - WARM_UP_EPOCHS) / (EPOCHS - WARM_UP_EPOCHS)))
    return FINAL_LEARNING_RATE + (1 - FINAL_LEARNING_RATE) * remaining


def train_step(network: nn.Module, optimizer: torch.optim.Optimizer, scaler: torch.amp.GradScaler,
               images: torch.Tensor, targets) -> torch.Tensor:
    """Do one update and return the losses, in the order of LOSSES."""
    with torch.autocast("cuda", dtype=torch.float16):
        output = network(images.to(memory_format=torch.channels_last), targets)
    optimizer.zero_grad(set_to_none=True)
    scaler.scale(output["total_loss"]).backward()
    scaler.unscale_(optimizer)
    nn.utils.clip_grad_norm_(network.parameters(), MAX_GRADIENT)
    scaler.step(optimizer)
    scaler.update()
    names = ("total_loss", "iou_loss", "conf_loss", "cls_loss", "l1_loss")
    return torch.stack([torch.as_tensor(output[name], device="cuda").detach().float() for name in names])


def save(network: nn.Module, path: Path) -> None:
    save_state(path, model=network.state_dict(), classes=CLASSES)


def save_state(path: Path, **state) -> None:
    """Save these values in one file; written to a second file first, so a stop halfway does no harm."""
    unfinished = path.with_suffix(".tmp")
    torch.save(state, unfinished)
    unfinished.replace(path)


def main() -> None:
    warnings.filterwarnings("ignore", category=FutureWarning)  # YOLOX uses older PyTorch names
    warnings.filterwarnings("ignore", message="The .grad attribute")
    torch.manual_seed(0)
    torch.backends.cudnn.benchmark = True
    run = sys.argv[1]
    best_path, last_path = MODELS / f"yolox_m_{run}.pth", MODELS / f"yolox_m_{run}_last.pth"
    state_path = TRAINING_SET / f"{run}.state"

    data = TrainingData(pd.read_parquet(TRAINING_SET / "objects.parquet"), TRAINING_IMAGES, BATCH)
    if not len(data):
        raise RuntimeError("Too few labelled frames in this video to fine-tune on it")
    validation = Validation()
    network = create_student(MODELS / "yolox_m.pth", CLASSES).train()
    average = ModelEMA(network, AVERAGING)
    optimizer, scaler = create_optimizer(network), torch.amp.GradScaler("cuda")

    if state_path.exists():
        state = torch.load(state_path, map_location="cuda", weights_only=False)
        network.load_state_dict(state["network"])
        average.ema.load_state_dict(state["average"])
        average.updates = state["updates"]
        optimizer.load_state_dict(state["optimizer"])
        scaler.load_state_dict(state["scaler"])
        data.random.bit_generator.state = state["random"]
        history = state["history"]
        print(f"Continuing after epoch {history[-1]['epoch']}", flush=True)
    else:
        save(network, last_path)
        history = [{"epoch": 0, **validation.score(last_path)}]
        print({name: round(value, 3) for name, value in history[0].items()}, flush=True)
    for epoch in range(history[-1]["epoch"] + 1, EPOCHS + 1):
        start, total = time.perf_counter(), torch.zeros(len(LOSSES), device="cuda")
        for step, (images, targets) in enumerate(data.epoch()):
            for group in optimizer.param_groups:
                group["lr"] = LEARNING_RATE * learning_rate(epoch - 1 + step / len(data))
            total += train_step(network, optimizer, scaler, images, targets)
            average.update(network)
            report((epoch - 1 + (step + 1) / len(data)) / EPOCHS)
        losses = dict(zip(LOSSES, (total / (step + 1)).tolist()))
        if not math.isfinite(losses["loss"]):
            raise RuntimeError(f"Training diverged in epoch {epoch}")
        trained = time.perf_counter() - start
        save(average.ema, last_path)
        history.append({"epoch": epoch, **losses, **validation.score(last_path), "seconds": trained})
        table = pd.DataFrame(history)
        table.to_csv(TRAINING_SET / f"{run}.csv", index=False)
        if table["mean AP"].iloc[-1] == table["mean AP"].max():
            save(average.ema, best_path)
        save_state(state_path, network=network.state_dict(), average=average.ema.state_dict(), updates=average.updates,
                   optimizer=optimizer.state_dict(), scaler=scaler.state_dict(),
                   random=data.random.bit_generator.state, history=history)
        print({name: round(value, 3) for name, value in history[-1].items()},
              f"total {time.perf_counter() - start:.0f} s", flush=True)


if __name__ == "__main__":
    main()
