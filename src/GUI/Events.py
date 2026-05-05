from typing import TYPE_CHECKING
if TYPE_CHECKING:
    from .App import App

def bind_events(app: "App"):
    app.video_label.bind("<Button-1>", lambda e: left_click(app, e))
    app.video_label.bind("<Button-2>", lambda e: middle_click(app, e))
    app.video_label.bind("<Button-3>", lambda e: right_click(app, e))
    app.video_label.bind("<KeyPress-q>", lambda e: app.root.quit())
    app.video_label.focus_set()


def left_click(app: "App", event):
    app.gate_handler.left_click((event.x, event.y))

def middle_click(app: "App", event):
    app.gate_handler.middle_click((event.x, event.y))

def right_click(app: "App", event):
    app.gate_handler.right_click((event.x, event.y))