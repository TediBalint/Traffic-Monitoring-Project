# Traffic Monitoring Project

Offline pipeline that turns traffic video into vehicle trajectories, similar to DataFromSky TrafficSurvey: one track per moving vehicle, with an ID, a class and an x/y position per frame.

## Code Requirements
- Imports at the top of the file, except to break a circular import.
- Keep pipeline stages (decode, detect, track, filter, export) in separate modules, with no GUI code in them.

## Approach
- Start basic, measure, then improve only what the scores show is weak.
- Detector baseline (done): YOLOX-m at 640 px, fine-tuned on boxes from a slower teacher (YOLOX-x at 640 and 1280 merged) with DataFromSky classes: `data/models/yolox_m_finetuned.pth`. Tracking baseline (done): ByteTrack, joining of broken pieces and a moving-only filter. Next: a second camera.
- Viewer baseline (done): `frontend/`, a web page that loads the tracking log and the video, and counts vehicles at gates. The pipeline only makes trajectories; everything about gates belongs in the viewer.
- Speed is crucial: measure it with every change to the detector.
- Dependencies must be free for closed-source use (Apache, MIT, BSD). **Do not use Ultralytics code or weights (AGPL-3.0)** in new code. TensorRT is the one exception: free to use, but under NVIDIA's own licence.
- About 4 TB of video is available, so compute is the limit, not data. Train on small, varied samples; don't process everything by default.

## Repo state
- `README.md`: what the project does, setup and use. Update it when one of these changes.
- `docs/progress.md`: approaches tried and their results. `docs/ideas.md`: approaches not tried yet. Keep both up to date, with no implementation details in either.
- `pipeline/`: the new code. `labels.py`, `decode.py`, `detect.py` (YOLOX and YOLOv9), `accelerate.py` (TensorRT), `split.py`, `benchmark.py` and `evaluate.py`. Run with the conda environment `traffic` (`~/miniconda3/envs/traffic/bin/python`); setup is in `requirements.txt`, weights go in `data/models/`.
- `pipeline/job.py`: which video, labels, frame rate and detector to use. Defaults to the sample video; the launcher sets environment variables (`TRAFFIC_...`) for another one. Never fix these in a module again. `report()` in it drives the progress bar.
- `launcher/`: tkinter window to process a video or fine-tune (`python -m launcher`). `jobs.py` runs the pipeline steps as separate programs and has no window code. Logs go to `data/logs/`. `data/videos.json` remembers file sizes, so two videos with one name are not mixed up.
- `data/benchmark/<video>/`: saved boxes per model, frames as JPEG and timings, from `python -m pipeline.benchmark` (add `YOLOX-x` to run only the teacher). `YOLOX-x both.parquet` is the teacher for distillation.
- `pipeline/dataset.py` builds `data/training/<video>/objects.parquet`: one row per box. `status` is `train`, or the reason to ignore that area. Tracks rejected by eye are in `pipeline/reviews/`.
- `python -m pipeline.train <run>` fine-tunes (`training_data.py` loads and augments, `student.py` is the network and loss) and resumes a stopped run. Start it with `setsid nohup`, or it dies with the session. `python -m pipeline.heldout val <run>` saves its boxes in `data/heldout/<video>/`.
- Tracking, in order: `python -m pipeline.detect_video` (boxes for every frame), then `python -m pipeline.build_tracks`, which uses `track.py` (ByteTrack), `join.py` (broken pieces) and `trajectories.py` (moving only, class, gaps). Hidden positions are filled in and marked `estimated`.
- `data/tracks/<video>/`: saved boxes, `trajectories.parquet` (the result) and timings. `score_tracks.py` computes HOTA and IDF1; `python -m pipeline.compare_steps` scores each improvement (about 5 minutes).
- `pipeline/export.py` writes the tracking log (`trajectories.parquet`). Its metadata key `tracking_log` holds the video size, fps and where the box centre is; the viewer needs it.
- `frontend/`: React and TypeScript, built into one file, `frontend/traffic-viewer.html`, that opens in Chrome or Edge without a server. Change the code in `frontend/src/`, then run `npm test` and `npm run build` in `frontend/`. Node comes from the conda environment `frontend` (`~/miniconda3/envs/frontend/bin`).
  - Counting (`gates.ts`, `statistics.ts`) has no interface code in it. Vehicles are counted by the middle of their box, once per gate and direction.
- `analysis/tracking evaluation.ipynb`: our trajectories against DataFromSky's on the whole video.
- `analysis/fine-tuning evaluation.ipynb`: validation and test results of the fine-tuned detector.
- `analysis/training set analysis.ipynb`: plots and sample sheets of that training set.
- `analysis/detector evaluation.ipynb`: plots the saved benchmark results. Show results as plots, not printed tables.
- `analysis/trajectory data analysis.ipynb`: checks of the labels against the video. Start here to understand the data.
- `data/`: videos and labels. Git-ignored, very large, never commit.
- `.gitignore` also ignores `tests/`; change that before adding tests there.

## Data facts
Sample: `data/2023-05-12-Tesco-83.mov` with labels in `data/trajectories.csv`.
- Video: 1280x720, 30 fps, H.264, 6 h, 19 GB. It is a Matroska file despite the `.mov` name.
- The first frame is at 0.02 s, not 0. Frame index is `round((pts - first_pts) * 30)`; skipping the offset gives the wrong frame by one.
- Labels are already in the video's pixels; don't rescale them.
- CSV: `;`-separated, one very long row per track. 10 metadata fields, then `x; y; speed; acceleration; time` repeated for every frame. Stream it row by row, and keep empty fields, or the columns shift.
- Labels are points, not boxes. The point lies 15% of the box height below the box centre.
- DataFromSky sometimes splits one vehicle into two tracks, and starts late or stops early near the image edges.
- Not every visible vehicle is labelled (far queue, parked cars, some near the edges), so an unmatched detection is not always a false positive.
- 92% of tracks are cars, and some rare-class labels are wrong (e.g. bicycles on car racks).

## Classes
Use DataFromSky's exact names. Present in the sample: Car, Van, Light Truck, Heavy Vehicle, Bus, Motorcycle, Bicycle, Pedestrian, Animal.

## Evaluation
- `pipeline/split.py` defines the split: minutes 38-48 of every hour are held out, alternating validation and test. A video shorter than an hour is divided in the same proportions. Never train or tune on test.
- Hold out whole time blocks, and whole cameras when there are several. Never split by random frames.
- Match by centre distance. Report HOTA, IDF1, ID switches, per-class accuracy and fps.

## Working on this machine
- WSL2 with about 7 GB RAM: never hold long clips as full-colour float arrays, and keep parallel video decoding small.
- `nvidia-smi` is at `/usr/lib/wsl/lib/nvidia-smi`, not on PATH. `ffmpeg` is not installed; PyAV works.
- Python environments come from Miniconda (`~/miniconda3/bin/conda`). Create them from conda-forge (`--override-channels -c conda-forge`), because the default channel has commercial licence terms. Install the packages with pip.
- Sample short clips by seeking; don't decode the full video just to check something.
