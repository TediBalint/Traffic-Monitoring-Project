"""YOLOX network set up for fine-tuning: DataFromSky classes and a loss that skips ignore areas."""
from pathlib import Path

import torch
from torch import nn
from torch.nn.functional import binary_cross_entropy_with_logits, one_hot
from yolox.exp import get_exp
from yolox.models import YOLOXHead

from pipeline.training_data import Targets

# COCO class whose output each new class starts from.
STARTING_CLASS = {"Car": 2, "Van": 2, "Light Truck": 7, "Heavy Vehicle": 7, "Bus": 5, "Motorcycle": 3, "Bicycle": 1,
                  "Pedestrian": 0}
BOX_WEIGHT = 5.0


class IgnoringHead(YOLOXHead):
    """YOLOX head that is neither rewarded nor punished for what it predicts inside ignore areas."""

    def get_output_and_grid(self, output, k, stride, dtype):
        # Half precision would round box coordinates to half a pixel.
        return super().get_output_and_grid(output.float(), k, stride, "torch.cuda.FloatTensor")

    def get_losses(self, imgs, x_shifts, y_shifts, expanded_strides, labels: Targets, outputs, origin_preds, dtype):
        x_shifts, y_shifts, strides = (torch.cat(part, 1).float() for part in (x_shifts, y_shifts, expanded_strides))
        boxes, objectness, classes = outputs[..., :4], outputs[..., 4], outputs[..., 5:]
        raw_boxes = torch.cat(origin_preds, 1).float()
        cells = torch.stack([(x_shifts[0] + 0.5) * strides[0], (y_shifts[0] + 0.5) * strides[0]], dim=1)

        positive = torch.zeros_like(objectness, dtype=torch.bool)
        ignored = torch.zeros_like(positive)
        box_targets, raw_targets, class_targets = [], [], []
        for i, (objects, areas) in enumerate(zip(labels.objects, labels.ignored)):
            ignored[i] = inside_any(cells, areas) | inside_any(boxes[i, :, :2].detach(), areas)
            if len(objects) == 0:
                continue
            matched_classes, positive[i], ious, matched, _ = self.get_assignments(
                i, len(objects), objects[:, 1:], objects[:, 0], boxes[i].detach(), strides, x_shifts, y_shifts,
                classes.detach(), objectness[..., None].detach())
            mask, target = positive[i], objects[matched, 1:]
            box_targets.append(target)
            class_targets.append(one_hot(matched_classes.long(), self.num_classes) * ious[:, None])
            raw_targets.append(self.get_l1_target(torch.zeros_like(target), target, strides[0][mask],
                                                  x_shifts[0][mask], y_shifts[0][mask]))

        count = max(int(positive.sum()), 1)
        counted = positive | ~ignored
        objectness_loss = binary_cross_entropy_with_logits(objectness[counted], positive[counted].float(), reduction="sum") / count
        if not box_targets:
            zero = outputs.sum() * 0
            return objectness_loss + zero, zero, objectness_loss, zero, zero, 0.0
        box_loss = BOX_WEIGHT * self.iou_loss(boxes[positive], torch.cat(box_targets)).sum() / count
        class_loss = binary_cross_entropy_with_logits(classes[positive], torch.cat(class_targets), reduction="sum") / count
        raw_loss = self.l1_loss(raw_boxes[positive], torch.cat(raw_targets)).sum() / count
        total = box_loss + objectness_loss + class_loss + raw_loss
        return total, box_loss, objectness_loss, class_loss, raw_loss, count / sum(map(len, labels.objects))

    def simota_matching(self, cost, pair_wise_ious, gt_classes, num_gt, fg_mask):
        """Same result as YOLOX's version, without its slow loop over objects."""
        candidates = min(10, pair_wise_ious.size(1))
        wanted = pair_wise_ious.topk(candidates, dim=1).values.sum(1).int().clamp(min=1)
        cheapest = cost.topk(candidates, dim=1, largest=False).indices
        chosen = torch.arange(candidates, device=cost.device)[None] < wanted[:, None]
        matching = torch.zeros_like(cost, dtype=torch.bool).scatter_(1, cheapest, chosen)

        shared = matching.sum(0) > 1  # an anchor wanted by several objects goes to the cheapest
        best = torch.zeros_like(matching).scatter_(0, cost.argmin(0, keepdim=True), True)
        matching = torch.where(shared[None], best, matching)

        used = matching.any(0)
        fg_mask[fg_mask.clone()] = used
        matched = matching[:, used].int().argmax(0)
        ious = (matching * pair_wise_ious).sum(0)[used]
        return len(matched), gt_classes[matched], ious, matched


def inside_any(points: torch.Tensor, areas: torch.Tensor) -> torch.Tensor:
    """Return for each point whether it lies in at least one area given as corners."""
    return ((points[:, None] >= areas[None, :, :2]) & (points[:, None] <= areas[None, :, 2:])).all(dim=2).any(dim=1)


def create_student(weights: Path, class_names: list[str], name: str = "yolox-m") -> nn.Module:
    """Load a COCO network and replace its class outputs, starting each from the most similar COCO class."""
    experiment = get_exp(exp_name=name)
    network = experiment.get_model()
    network.load_state_dict(torch.load(weights, map_location="cpu", weights_only=False)["model"])
    old_ids = [STARTING_CLASS[class_name] for class_name in class_names]
    state = {key: value[old_ids] if key.startswith("cls_preds") else value
             for key, value in network.head.state_dict().items()}
    head = IgnoringHead(len(class_names), experiment.width, act=experiment.act)
    head.load_state_dict(state)
    head.use_l1 = True  # YOLOX adds this loss whenever strong augmentation is off
    for module in head.modules():
        if isinstance(module, nn.BatchNorm2d):
            module.eps, module.momentum = 1e-3, 0.03  # YOLOX's own settings
    network.head = head
    return network.cuda().to(memory_format=torch.channels_last)
