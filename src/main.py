import cv2
import time
from ultralytics import YOLO
from Handlers import BoxHandler, FrameHandler, GateHandler, Tracker
from Models import TrackerConfig, FrameHandlerConfig, BasicConfig
from GUI import App, get_startup_selection

tracker_config = TrackerConfig()
frame_handler_config = FrameHandlerConfig()

model = YOLO(BasicConfig.MODEL_PATH)

selection = get_startup_selection(BasicConfig.VIDEO_PATH)
if selection is None:
    raise SystemExit(0)

capture = cv2.VideoCapture(selection.video_path)
capture.set(cv2.CAP_PROP_POS_MSEC, BasicConfig.START_TIME_SEC * 1000)
if not capture.isOpened():
    raise RuntimeError(f"Cannot open video: {selection.video_path}")

gate_handler = GateHandler()
tracker = Tracker(tracker_config, gate_handler.gates)
# TODO: Wire in your box classifier model here and pass it to BoxHandler
# classifier = load_your_classifier_model()
box_handler = BoxHandler(model.names, tracker, classifier=None)
frame_handler = FrameHandler(capture, model, frame_handler_config, box_handler, gate_handler, False)

if selection.mode == "preview":
    gui = App(capture, frame_handler, gate_handler)
    gui.run()
else:
    start_time = time.time()
    processed_frames = 0
    while frame_handler.process_frame_only():
        processed_frames += 1
        if processed_frames % 100 == 0:
            elapsed = max(time.time() - start_time, 1e-6)
            print(f"Processed {processed_frames} frames in {elapsed:.2f}s ({processed_frames / elapsed:.2f} FPS)")

capture.release()
cv2.destroyAllWindows()