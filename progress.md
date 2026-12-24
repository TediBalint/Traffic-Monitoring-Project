# Progress

What we tried and what came out, newest first. Results only; ideas we have not tried are in `ideas.md`.

Unless noted: one camera (2023-05-12 Tesco video), pretrained models, RTX 5070 Ti.

## 2026-12-24: Tracking the whole video
ByteTrack on the fine-tuned detector, all six hours, against DataFromSky's 20,194 tracks. Each row adds one change.

| | HOTA | IDF1 | ID switches | One unbroken track |
|---|---|---|---|---|
| Plain ByteTrack | 70.2 | 83.8 | 1,978 | 91.6% |
| + DataFromSky's reference point | 76.7 | 84.0 | 1,935 | 91.9% |
| + one track per vehicle | 78.1 | 85.7 | 1,267 | 93.4% |
| + joining pieces | **80.9** | **89.7** | **760** | **95.0%** |

- DataFromSky's point lies a bit below the middle of the vehicle. Using the same point gave the largest HOTA gain.
- Test gates: within 3% of DataFromSky at eight of nine gate directions, and 1.7% average difference per quarter of an hour. At the ninth we count 14% more, because DataFromSky loses vehicles before the gate.
- Class is right for over 99% of vehicles. 7 of 15 bicycles are called Pedestrian.
- Speed: about 12.6 minutes for six hours (860 fps), of which tracking is 1.3 minutes.
- Parts not used for detector training score about 1 point lower than the rest. Settings were chosen on the first two hours; the other four score the same or better.
- Where one of our tracks covers two of DataFromSky's, 18 of 24 checked cases were one vehicle that DataFromSky split.
- Tried without gain: slowing down hidden vehicles in the prediction, and removing cars on transporters and separate riders (only 17 tracks).
- **Outcome:** good enough as a baseline. Weak spots: waiting cars hidden by trucks and buses, pedestrians and cyclists, and cars on transporters.

## 2026-12-24: YOLOX-m 640 fine-tuned on DataFromSky classes
20 epochs on the training set below, 32 minutes. Epoch 13 was best on validation. Results on the test part, run once; every model at the score threshold that gave 0.8 unlabelled near-road boxes per frame on validation. Class columns are averaged per vehicle.

| Labels found, % | Near road | Far queue | Van | Light Truck | Heavy Vehicle | Bus | Pedestrian |
|---|---|---|---|---|---|---|---|
| **YOLOX-m 640, fine-tuned** | **98.7** | **98.8** | **98** | **94** | **94** | **99** | 81 |
| YOLOX-m 640, pretrained | 95.9 | 93.4 | 96 | 84 | 78 | 89 | 80 |
| Teacher (YOLOX-x, both sizes) | 97.5 | 97.1 | 95 | 80 | 89 | 81 | **95** |

Vehicles with the right class on test, with one vote per vehicle: Car 1,407 of 1,411, Van 80 of 91, Light Truck 24 of 28, Heavy Vehicle 5 of 7, Bus 20 of 21, Motorcycle 3 of 3, Bicycle 1 of 3, Pedestrian 7 of 7.

- Same speed as before: about 1,250 fps for detection.
- Validation levelled off after about 4 epochs.
- Bicycles are often called Pedestrian. The rider usually has a separate box, which training ignored.
- One waiting truck made up 42% of the Heavy Vehicle labels in validation, so scores now give every vehicle the same weight.
- Validation has no real bicycle: its only one was on a car roof.
- **Outcome:** use this detector for tracking. Weak spots: bicycles, pedestrians, and Light Truck against Heavy Vehicle.

## 2026-12-24: Training set for fine-tuning
Teacher boxes (YOLOX-x, both sizes) with DataFromSky classes, from the five training hours.

| Class | Boxes | Vehicles | Share from the 5 most-seen vehicles |
|---|---|---|---|
| Car | 88,535 | 14,258 | 1% |
| Van | 5,077 | 739 | 9% |
| Light Truck | 2,473 | 255 | 17% |
| Heavy Vehicle | 865 | 58 | 44% |
| Bus | 976 | 139 | 11% |
| Motorcycle | 319 | 23 | 58% |
| Bicycle | 194 | 9 | 72% |
| Pedestrian | 1,732 | 66 | 24% |

- 98% of the labels got a usable box. The rest, and everything without a label, is ignored in training: about 28 areas per frame against 9 training boxes.
- Every motorcycle, bicycle and heavy vehicle track was checked by eye: 2 motorcycles (on trailers) and 2 bicycles (on car racks) were removed.
- Labels continue behind other vehicles. Matching by position alone gave hidden pedestrians the box of the truck in front, so only compatible kinds are matched now.
- **Outcome:** ready for training. Rare classes rest on very few vehicles.

## 2026-12-23: Large benchmark of the pretrained detectors
11,520 frames from the five training hours: one every 2 seconds, plus five along every rare-class track. Replaces the smaller tests of 12-22 and 12-23. One hour is held out (30 minutes validation, 30 minutes test) and has not been used.

Near road is measured at an equal number of unlabelled boxes; the class columns at a score threshold of 0.25, averaged per vehicle. "Both" means 1280 and 640 px merged. Speed is detection only; YOLOX on TensorRT, YOLOv9 on PyTorch.

| Model | Near road | Light Truck | Heavy Vehicle | Bus | Motorcycle | Pedestrian | fps |
|---|---|---|---|---|---|---|---|
| YOLOX-x both | 98.2% | 95% | 86% | 87% | 96% | 93% | 112 |
| YOLOX-x 1280 | 97.9% | 88% | 82% | 72% | 96% | 93% | 145 |
| YOLOX-x 640 | 97.9% | 92% | 83% | 86% | 86% | 71% | 504 |
| YOLOX-m both | 97.7% | 93% | 86% | 88% | 95% | 93% | 297 |
| YOLOX-m 1280 | 97.6% | 86% | 79% | 73% | 94% | 93% | 406 |
| YOLOX-m 640 | 96.0% | 89% | 81% | 84% | 86% | 63% | 1148 |
| YOLOv9-m 1280 | 97.5% | 84% | 78% | 71% | 89% | 93% | 152 |
| YOLOv9-m 640 | 95.5% | 88% | 79% | 82% | 78% | 69% | 504 |

- Merging both sizes works: 640 finds the large close vehicles, 1280 the small ones.
- YOLOX-x at 640 matches the 1280 models on the near road at a higher speed.
- Correction: the 1-point lead of YOLOX-m over YOLOv9-m in the small test was mostly chance. At 1280 they are equal; YOLOX-m is faster.
- The whole run took 4.7 minutes, plus about 3 minutes of one-time setup.
- **Outcome:** YOLOX-x at both sizes is the teacher. Its boxes are saved for all 11,520 frames.

## 2026-12-23: Making detection faster
YOLOX-m, frames per second at the best batch size.

| | 640 px | 1280 px |
|---|---|---|
| PyTorch, first version (batch 8) | 416 | 177 |
| PyTorch, improved | 784 | 243 |
| TensorRT | 1200 | 411 |
| TensorRT, including video decoding | 858 | 374 |

- Larger batches: no gain beyond 8 (1280 px) to 16 (640 px) images. Free GPU memory does not buy speed.
- `torch.compile`: about 20% faster network, less than TensorRT, so not used.
- TensorRT finds the same boxes as PyTorch.
- **Outcome:** far above the 30 fps goal. At 640 px, video decoding (about 950 fps) is now the limit. Tracking is not included yet.

## 2026-12-22: Which pretrained detector? (small test, replaced by the large benchmark)
480 frames, near-road labels found at an equal number of unlabelled boxes.

| Model | Near road | Far queue |
|---|---|---|
| YOLOX-m 1280 | 97.9% | 94% |
| YOLOv9-m 1280 | 96.9% | 91% |
| YOLOX-m 640 | 96.4% | 92% |
| YOLOv9-m 640 | 95.2% | 84% |

- Weak spots: buses and trucks close to the camera, and no Van, Light Truck or Heavy Vehicle class.
- Most detections without a label that we looked at were real vehicles or people, so false alarms are not measured yet.
- **Outcome:** YOLOX-m chosen over YOLOv9-m. The accuracy lead did not hold in the large benchmark; the speed lead did.

## 2026-12-22: Is the DataFromSky data usable?
- 20,194 tracks over 6 hours, no gaps, aligned with the video to about 0.1 frame.
- 92% cars. Rare classes are very small (75 heavy vehicles, 32 motorcycles, 15 bicycles) and contain wrong labels.
- The far queue, parked cars and some edge vehicles have no label.
- **Outcome:** usable for training, if unlabelled vehicles are not treated as background and rare classes are checked by eye.
