import tkinter as tk
from tkinter import filedialog, messagebox
from PIL import Image, ImageTk
from Handlers import FrameHandler, GateHandler
from .Menu import setup_menu
from .Events import bind_events
from .Video import update_frame
import cv2


class App:
    def __init__(self, capture: cv2.VideoCapture, frame_handler: FrameHandler, gate_handler: GateHandler):
        self.root = tk.Tk()
        self.root.title("Traffic Analyzer")

        self.capture = capture
        self.frame_handler = frame_handler
        self.gate_handler = gate_handler

        self.video_label = tk.Label(self.root)
        self.video_label.pack()

        setup_menu(self)
        bind_events(self)

    def run(self):
        update_frame(self)
        self.root.mainloop()