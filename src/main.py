import cv2
from ultralytics import YOLO
from Handlers import BoxHandler, FrameHandler, GateHandler, Tracker
from Models import TrackerConfig, FrameHandlerConfig
from GUI import App

VIDEO_PATH = "./data/data.mov"
MODEL_PATH = "./data/models/yolo11m.pt"
START_TIME_SEC = int(3 * 60 * 60)
CV2RENDER = False

tracker_config = TrackerConfig()
frame_handler_config = FrameHandlerConfig()

model = YOLO(MODEL_PATH)

capture = cv2.VideoCapture(VIDEO_PATH)
capture.set(cv2.CAP_PROP_POS_MSEC, START_TIME_SEC * 1000)
if not capture.isOpened():
    raise RuntimeError("Cannot open video")

gate_handler = GateHandler()
tracker = Tracker(tracker_config, gate_handler.gates)
box_handler = BoxHandler(model.names, tracker)
frame_handler = FrameHandler(capture, model, frame_handler_config, box_handler, gate_handler, CV2RENDER)

if not CV2RENDER:
    gui = App(capture, frame_handler, gate_handler)
    gui.run()
else:
    while True:
        frame = frame_handler.handle_frame() 
        if frame is None:
            break