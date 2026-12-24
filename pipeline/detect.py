"""Pretrained object detectors behind one common interface."""
from pathlib import Path

import numpy as np
import torch
import yolo
from omegaconf import OmegaConf
from torch import nn
from torchvision.ops import batched_nms, nms
from yolo.model.yolo import create_model
from yolo.utils.bounding_box_utils import Vec2Box
from yolox.exp import get_exp
from yolox.utils import fuse_model

from pipeline.accelerate import TensorRtNetwork
from pipeline.detections import Detections

# COCO class ids that matter for traffic.
TRAFFIC_CLASSES = {0: "person", 1: "bicycle", 2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}
STRIDE = 32  # both networks need input sides divisible by this
PADDING_VALUE = 114
NMS_IOU = 0.65


def merge_detections(first: Detections, second: Detections) -> Detections:
    """Combine two detectors' results for one image, keeping the most confident box per object."""
    boxes = np.concatenate([first.boxes, second.boxes])
    scores = np.concatenate([first.scores, second.scores])
    classes = np.concatenate([first.classes, second.classes])
    kept = nms(torch.from_numpy(boxes), torch.from_numpy(scores), NMS_IOU).numpy()
    return Detections(boxes[kept], scores[kept], classes[kept])


class Detector:
    """Handles resizing, thresholding and NMS; subclasses only run their network."""

    def __init__(self, input_width: int, classes: dict[int, str] = TRAFFIC_CLASSES):
        """`classes` maps the network's class ids to names; other ids are dropped."""
        self.input_width, self.classes = input_width, classes

    def detect(self, images: np.ndarray, min_score: float) -> list[Detections]:
        """Detect traffic objects in a batch of RGB images shaped (n, height, width, 3)."""
        scale = self.input_width / images.shape[2]
        with torch.inference_mode():
            boxes, scores = self.predict(self._prepare(images, scale))
            return self._select(boxes / scale, scores, min_score)

    def predict(self, batch: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return boxes (n, anchors, 4) as x1y1x2y2 and class scores (n, anchors, 80), both float32."""
        raise NotImplementedError

    def _prepare(self, images: np.ndarray, scale: float) -> torch.Tensor:
        batch = torch.from_numpy(images).cuda().permute(0, 3, 1, 2).float()
        if scale != 1:
            batch = nn.functional.interpolate(batch, scale_factor=scale, mode="bilinear", antialias=scale < 1)
        height, width = batch.shape[2:]
        padding = (0, -width % STRIDE, 0, -height % STRIDE)
        return nn.functional.pad(batch, padding, value=PADDING_VALUE)

    def _select(self, boxes: torch.Tensor, scores: torch.Tensor, min_score: float) -> list[Detections]:
        """Threshold and NMS for the whole batch at once; a loop over images is far slower."""
        class_ids = torch.tensor(list(self.classes), device=scores.device)
        best_scores, best = scores[..., class_ids].max(dim=2)
        image_ids, anchor_ids = torch.nonzero(best_scores >= min_score, as_tuple=True)
        boxes, best_scores, best = (t[image_ids, anchor_ids] for t in (boxes, best_scores, best))
        # NMS across classes, so one vehicle is not reported as both car and truck.
        kept = batched_nms(boxes, best_scores, image_ids, NMS_IOU)
        boxes, best_scores, best, image_ids = (t[kept].cpu().numpy() for t in (boxes, best_scores, best, image_ids))
        names = np.array(list(self.classes.values()))[best]
        return [Detections(boxes[m], best_scores[m], names[m]) for m in (image_ids == i for i in range(len(scores)))]


class YoloxDetector(Detector):
    def __init__(self, weights: Path, input_width: int, name: str = "yolox-m", tensorrt_batch: int | None = None):
        """Set `tensorrt_batch` to the largest batch size to run on TensorRT instead of PyTorch."""
        checkpoint = torch.load(weights, map_location="cpu", weights_only=False)
        experiment = get_exp(exp_name=name)
        if "classes" in checkpoint:  # fine-tuned by us; the original weights use COCO classes
            super().__init__(input_width, dict(enumerate(checkpoint["classes"])))
            experiment.num_classes = len(checkpoint["classes"])
        else:
            super().__init__(input_width)
        network = experiment.get_model()
        network.load_state_dict(checkpoint["model"])
        network.head.decode_in_inference = False  # done in _decode, because half precision rounds large coordinates
        self.network = fuse_model(network).cuda().eval().half().to(memory_format=torch.channels_last)
        if tensorrt_batch:
            self.network = TensorRtNetwork(self.network, weights, input_width, tensorrt_batch)

    def predict(self, batch: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        bgr = batch.flip(1).half()  # YOLOX expects BGR in 0-255
        return self._decode(self.network(bgr).float(), *batch.shape[2:])

    @staticmethod
    def _decode(output: torch.Tensor, height: int, width: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Turn grid offsets into pixel boxes, and combine objectness with class scores."""
        cells, strides = [], []
        for stride in (8, 16, 32):
            rows, columns = torch.meshgrid(torch.arange(height // stride), torch.arange(width // stride), indexing="ij")
            cells.append(torch.stack([columns, rows], dim=-1).reshape(-1, 2))
            strides.append(torch.full((rows.numel(), 1), stride))
        cells, strides = torch.cat(cells).to(output.device), torch.cat(strides).to(output.device)
        centers = (output[..., :2] + cells) * strides
        half_sizes = output[..., 2:4].exp() * strides / 2
        boxes = torch.cat([centers - half_sizes, centers + half_sizes], dim=-1)
        return boxes, output[..., 4:5] * output[..., 5:]


class Yolov9Detector(Detector):
    def __init__(self, weights: Path, input_width: int, name: str = "v9-m"):
        super().__init__(input_width)
        config = OmegaConf.load(Path(yolo.__file__).parent / "config" / "model" / f"{name}.yaml")
        del config.model.auxiliary  # only used during training; slows inference down
        network = create_model(config, weight_path=weights).eval()
        self.to_boxes = Vec2Box(network, config.anchor, (input_width, input_width), "cuda")
        self.network = network.cuda()

    def predict(self, batch: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        height, width = batch.shape[2:]
        self.to_boxes.update((width, height))
        with torch.autocast("cuda", dtype=torch.float16):
            output = self.network(batch / 255)["Main"]
        class_logits, _, boxes = self.to_boxes([[part.float() for part in level] for level in output])
        return boxes, class_logits.sigmoid()
