# Traffic Monitoring Project

Turns traffic video into vehicle trajectories and counts, similar to DataFromSky TrafficSurvey. Every moving vehicle gets an ID, a class and a position in every frame. You then draw gates across the roads in a viewer, which counts the vehicles that pass.

It works offline on recorded video, in two parts:

1. **Launcher**: a small window that processes a video, or fine-tunes the detector on a new camera.
2. **Viewer**: a web page that opens the result, shows it on the video and counts vehicles at gates.

Classes: Car, Van, Light Truck, Heavy Vehicle, Bus, Motorcycle, Bicycle and Pedestrian.

## Results

Measured on one camera (six hours, 20,194 DataFromSky tracks) with an RTX 5070 Ti:

| | |
|---|---|
| Speed | 12.6 minutes for six hours of video (860 fps) |
| Tracking | HOTA 80.9, IDF1 89.7 |
| Right class | over 99% of vehicles |
| Gate counts | within 3% of DataFromSky at eight of nine gate directions |

It has not been tested on a second camera yet. All results are in [docs/progress.md](docs/progress.md).

## Setup

You need an NVIDIA graphics card and [Miniconda](https://docs.conda.io/en/latest/miniconda.html). It was developed on WSL2.

1. Follow the steps at the top of `requirements.txt`. They create the conda environment `traffic` with Python, PyTorch, the packages and the two detectors.
2. Put the weights in `data/models/`. They are not in the repository.

| File | Needed for |
|---|---|
| `yolox_m_finetuned.pth` | processing video |
| `yolox_m.pth`, `yolox_x.pth` | fine-tuning |
| `yolov9_m.pt` | only the full detector benchmark |

## Use

### Process a video

```bash
conda activate traffic
python -m launcher
```

Run it from the project folder. Choose **Process video**, pick the video and press **Start**. The result is `data/tracks/<video>/trajectories.parquet`.

### Count vehicles

Open `frontend/traffic-viewer.html` in browser; it needs no server. Load the `trajectories.parquet` file, draw gates across the roads, and load the video too if you want to see the vehicles. Counts per gate, over time and per route can be downloaded as CSV.

### Fine-tune on another camera

Choose **Finetune** in the launcher, and pick the video and its `trajectories.csv` from DataFromSky. The new detector is named after the video, and can then be chosen under **Detector** when processing. The existing detector is kept.

### Good to know

- Only 16:9 videos are supported. The tracking settings were chosen at 1280x720.
- A stopped job continues where it was when you start it again with the same files.
- Results are saved by video name, so give every video its own name.
- Fine-tuning holds out part of the video to check itself, so use a long recording with many vehicles.
- Logs are in `data/logs/`.

## Folders

| Folder | Contents |
|---|---|
| `launcher/` | the window that starts the pipeline |
| `pipeline/` | detection, tracking, training and evaluation; each step also runs by itself, e.g. `python -m pipeline.detect_video` |
| `frontend/` | the viewer (React and TypeScript) |
| `analysis/` | notebooks that check the data and plot the results |
| `docs/` | [progress.md](docs/progress.md): what was tried and the results; [ideas.md](docs/ideas.md): what was not tried yet |
| `data/` | videos, labels, weights and results; not in the repository |

To change the viewer, edit `frontend/src/`, then in `frontend/` run `npm install` once, and `npm test` and `npm run build` after each change.
