"""A small window to process a video or fine-tune the detector.

Usage: python -m launcher
"""
import tkinter as tk
from pathlib import Path
from queue import Empty, Queue
from tkinter import filedialog, messagebox, ttk

from launcher.jobs import JobError, Runner, finetune_job, list_models, process_job

PROCESS, FINETUNE = "Process video", "Finetune"
VIDEO_FILES = [("Videos", "*.mov *.mp4 *.mkv *.avi *.MOV *.MP4 *.MKV *.AVI"), ("All files", "*")]
LABEL_FILES = [("DataFromSky trajectories", "*.csv"), ("All files", "*")]
POLL = 100  # milliseconds between looking for news from the running job


class Launcher(ttk.Frame):
    def __init__(self, window: tk.Tk):
        super().__init__(window, padding=16)
        self.window, self.runner, self.news = window, None, Queue()
        self.task, self.model = tk.StringVar(value=PROCESS), tk.StringVar()
        self.video, self.labels = tk.StringVar(), tk.StringVar()
        self.percent, self.status = tk.IntVar(), tk.StringVar(value="Choose a video to begin.")
        self.columnconfigure(1, weight=1)

        self.task_box = self._dropdown(0, "Task", self.task, [PROCESS, FINETUNE])
        self.task_box.bind("<<ComboboxSelected>>", lambda _: self._show_task())
        self.inputs = [self.task_box, self._file(1, "Video", self.video, VIDEO_FILES)]
        self.model_box = self._dropdown(2, "Detector", self.model, [])
        self.inputs += [self.model_box, self._file(3, "Trajectories (.csv)", self.labels, LABEL_FILES)]
        self.only_for = {PROCESS: self.grid_slaves(row=2), FINETUNE: self.grid_slaves(row=3)}

        self.button = ttk.Button(self, command=self._start)
        self.button.grid(row=4, column=0, columnspan=3, sticky="ew", pady=(12, 8))
        ttk.Progressbar(self, variable=self.percent, maximum=100).grid(row=5, column=0, columnspan=2, sticky="ew")
        self.percent_label = ttk.Label(self, width=5, anchor="e")
        self.percent_label.grid(row=5, column=2, sticky="e")
        ttk.Label(self, textvariable=self.status, wraplength=520, justify="left").grid(
            row=6, column=0, columnspan=3, sticky="w", pady=(8, 0))

        window.protocol("WM_DELETE_WINDOW", self._close)
        self._show_progress(0)
        self._set_running(False)
        self._poll()

    def _dropdown(self, row: int, name: str, value: tk.StringVar, options: list[str]) -> ttk.Combobox:
        ttk.Label(self, text=name).grid(row=row, column=0, sticky="w", pady=4, padx=(0, 12))
        box = ttk.Combobox(self, textvariable=value, values=options, state="readonly", width=48)
        box.grid(row=row, column=1, columnspan=2, sticky="ew")
        return box

    def _file(self, row: int, name: str, value: tk.StringVar, types: list[tuple[str, str]]) -> ttk.Button:
        def choose() -> None:
            if path := filedialog.askopenfilename(parent=self.window, title=name, filetypes=types):
                value.set(path)

        ttk.Label(self, text=name).grid(row=row, column=0, sticky="w", pady=4, padx=(0, 12))
        ttk.Entry(self, textvariable=value, state="readonly").grid(row=row, column=1, sticky="ew")
        button = ttk.Button(self, text="Browse…", command=choose)
        button.grid(row=row, column=2, padx=(8, 0))
        return button

    def _show_task(self) -> None:
        """Show only the inputs that the chosen task needs."""
        for task, widgets in self.only_for.items():
            for widget in widgets:
                widget.grid() if task == self.task.get() else widget.grid_remove()

    def _set_running(self, running: bool) -> None:
        for widget in self.inputs:
            widget.state(["disabled" if running else "!disabled"])
        self.button.configure(text="Stop" if running else "Start", command=self._stop if running else self._start)
        if not running:
            self.runner = None
            models = list_models()
            self.model_box.configure(values=models)
            if self.model.get() not in models:
                self.model.set(models[0] if models else "")
            self._show_task()

    def _show_progress(self, percent: int) -> None:
        self.percent.set(percent)
        self.percent_label.configure(text=f"{percent}%")

    def _start(self) -> None:
        video, labels = self.video.get(), self.labels.get()
        try:
            if not video:
                raise JobError("Choose a video first.")
            if self.task.get() == PROCESS:
                if not self.model.get():
                    raise JobError("There is no detector in data/models yet. Fine-tune one first.")
                job = process_job(Path(video), self.model.get())
            else:
                if not labels:
                    raise JobError("Choose the trajectories file first.")
                job = finetune_job(Path(video), Path(labels))
        except (JobError, OSError) as error:
            messagebox.showerror("Cannot start", str(error), parent=self.window)
            return
        self._show_progress(0)
        self._set_running(True)
        # Tkinter may only be used from its own thread, so the job puts its news in a queue.
        self.runner = Runner(job, lambda percent, text: self.news.put(("progress", percent, text)),
                             lambda problem: self.news.put(("end", problem, job.result)))

    def _stop(self) -> None:
        self.status.set("Stopping…")
        self.runner.stop()

    def _poll(self) -> None:
        try:
            while True:
                kind, value, text = self.news.get_nowait()
                if kind == "progress":
                    self._show_progress(value)
                    if not self.runner.stopped:
                        self.status.set(f"{text}…")
                else:
                    self._set_running(False)
                    if value is None:
                        self._show_progress(100)
                    self.status.set(f"Done. {text}" if value is None else value)
        except Empty:
            pass
        self.after(POLL, self._poll)

    def _close(self) -> None:
        if self.runner:
            if not messagebox.askyesno("Still working", "Stop the running job and close? It can be continued later.",
                                       parent=self.window):
                return
            if self.runner:  # it may have ended while the question was open
                self.runner.stop()
        self.window.destroy()


def main() -> None:
    window = tk.Tk()
    window.title("Traffic monitoring")
    window.resizable(False, False)
    Launcher(window).pack(fill="both", expand=True)
    window.mainloop()


if __name__ == "__main__":
    main()
