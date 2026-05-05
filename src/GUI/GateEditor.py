import tkinter as tk
from tkinter import messagebox
from typing import TYPE_CHECKING
if TYPE_CHECKING:
    from .App import App


class GateEditor(tk.Toplevel):
    def __init__(self, app: "App"):
        super().__init__(app.root)

        self.app = app
        self.title("Gate Editor")
        self.geometry("350x300")

        self.selected_gate_id = None

        self.create_widgets()
        self.refresh_gate_list()

    def create_widgets(self):
        self.listbox = tk.Listbox(self)
        self.listbox.pack(fill="both", expand=True)
        self.listbox.bind("<<ListboxSelect>>", self.on_select)

        tk.Label(self, text="Gate Label:").pack()

        self.label_entry = tk.Entry(self)
        self.label_entry.pack()

        tk.Button(self, text="Update Label", command=self.update_label).pack(pady=5)
        tk.Button(self, text="Delete Gate", command=self.delete_gate).pack()

    def refresh_gate_list(self):
        self.listbox.delete(0, tk.END)

        for gate in self.app.gate_handler.gates.values():
            self.listbox.insert(tk.END, f"ID {gate.gate_id} | Label: {gate.label}")

    def on_select(self, event):
        if not self.listbox.curselection():
            return

        index = self.listbox.curselection()[0]

        gate = list(self.app.gate_handler.gates.values())[index]

        self.selected_gate_id = gate.gate_id

        self.label_entry.delete(0, tk.END)
        self.label_entry.insert(0, gate.label)

    def update_label(self):
        if self.selected_gate_id is None:
            return

        new_label = self.label_entry.get().strip()

        gate = self.app.gate_handler.gates[self.selected_gate_id]
        gate.label = new_label

        self.refresh_gate_list()

    def delete_gate(self):
        if self.selected_gate_id is None:
            return

        del self.app.gate_handler.gates[self.selected_gate_id]
        self.selected_gate_id = None

        self.refresh_gate_list()
        self.label_entry.delete(0, tk.END)