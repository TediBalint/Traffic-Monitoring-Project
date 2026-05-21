import tkinter as tk
from tkinter import filedialog, messagebox
from dataclasses import dataclass


@dataclass(frozen=True)
class StartupSelection:
    video_path: str
    mode: str


class StartupDialog:
    def __init__(self, default_video_path: str):
        self.selection: StartupSelection | None = None

        self.root = tk.Tk()
        self.root.title("Traffic Analyzer - Startup")
        self.root.geometry("700x150")
        self.root.resizable(False, False)

        tk.Label(self.root, text="Video file:").pack(anchor="w", padx=10, pady=(10, 2))

        path_row = tk.Frame(self.root)
        path_row.pack(fill="x", padx=10)

        self.path_var = tk.StringVar(value=default_video_path)
        self.path_entry = tk.Entry(path_row, textvariable=self.path_var)
        self.path_entry.pack(side="left", fill="x", expand=True)

        tk.Button(path_row, text="Browse...", command=self._browse_file).pack(side="left", padx=(8, 0))

        action_row = tk.Frame(self.root)
        action_row.pack(fill="x", padx=10, pady=16)

        tk.Button(
            action_row,
            text="Preview Processing",
            command=lambda: self._start("preview"),
            width=24,
        ).pack(side="left")

        tk.Button(
            action_row,
            text="Processing Only (Fast)",
            command=lambda: self._start("process_only"),
            width=24,
        ).pack(side="left", padx=(8, 0))

        tk.Button(action_row, text="Cancel", command=self._cancel, width=12).pack(side="right")

    def run(self):
        self.root.mainloop()
        return self.selection

    def _browse_file(self):
        file_path = filedialog.askopenfilename(
            title="Select video file",
            filetypes=[
                ("Video files", "*.mp4 *.mov *.avi *.mkv *.m4v"),
                ("All files", "*.*"),
            ],
        )
        if file_path:
            self.path_var.set(file_path)

    def _start(self, mode: str):
        video_path = self.path_var.get().strip()
        if not video_path:
            messagebox.showerror("Missing file", "Please select a video file.")
            return

        self.selection = StartupSelection(video_path=video_path, mode=mode)
        self.root.destroy()

    def _cancel(self):
        self.selection = None
        self.root.destroy()


def get_startup_selection(default_video_path: str):
    return StartupDialog(default_video_path).run()
