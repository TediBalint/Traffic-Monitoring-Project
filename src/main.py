import cv2
from ultralytics import YOLO
from Handlers import BoxHandler, FrameHandler, GateHandler, Tracker
from Models import TrackerConfig, FrameHandlerConfig, BasicConfig
from GUI import App

tracker_config = TrackerConfig()
frame_handler_config = FrameHandlerConfig()

model = YOLO(BasicConfig.MODEL_PATH)

capture = cv2.VideoCapture(BasicConfig.VIDEO_PATH)
capture.set(cv2.CAP_PROP_POS_MSEC, BasicConfig.START_TIME_SEC * 1000)
if not capture.isOpened():
    raise RuntimeError("Cannot open video")

gate_handler = GateHandler()
tracker = Tracker(tracker_config, gate_handler.gates)
box_handler = BoxHandler(model.names, tracker)
frame_handler = FrameHandler(capture, model, frame_handler_config, box_handler, gate_handler, BasicConfig.CV2RENDER)

if not BasicConfig.CV2RENDER:
    gui = App(capture, frame_handler, gate_handler)
    gui.run()
else:
    while True:
        frame = frame_handler.handle_frame() 
        if frame is None:
            break