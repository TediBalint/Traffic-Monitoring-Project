from tkinter import filedialog, messagebox
from typing import TYPE_CHECKING
if TYPE_CHECKING:
    from .App import App

def save_data(app: "App"):
        file_path = filedialog.asksaveasfilename(
            defaultextension=".csv",
            filetypes=[("CSV files", "*.csv")]
        )

        if file_path:
            try:
                app.frame_handler.box_handler.tracker.save_gate_crosses(file_path)
                messagebox.showinfo("Success", f"Saved to {file_path}")
            except Exception as e:
                messagebox.showerror("Error", str(e))
    
def save_gates_menu(app: "App"):
    file_path = filedialog.asksaveasfilename(
        defaultextension=".csv",
        filetypes=[("CSV files", "*.csv")]
    )

    if file_path:
        app.gate_handler.save_gates(file_path)
        messagebox.showinfo("Success", "Gates saved")


def load_gates_menu(app: "App"):
    file_path = filedialog.askopenfilename(
        filetypes=[("CSV files", "*.csv")]
    )

    if file_path:
        app.gate_handler.load_gates(file_path)
        messagebox.showinfo("Success", "Gates loaded")