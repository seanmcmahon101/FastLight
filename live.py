"""Local interactive GPU preview. All statistics describe the latest individual frame."""

import json
import tkinter as tk
import webbrowser
from datetime import datetime
from pathlib import Path
from tkinter import messagebox, ttk

import numpy as np
from PIL import Image, ImageTk

ROOMS = {
    "Diffuse": "diffuse",
    "Cool light": "dynamic",
    "Glossy": "glossy",
    "Hidden light": "hidden",
}
MODES = {
    "Research preview": "preview",
    "FastLight 3": "reconstruct",
    "FastLight 3 raw": "unfiltered",
    "Preview + ReSTIR DI": "restir",
    "Fixed spatial filter": "fixed",
    "Incident cache": "incident",
    "Sobol path tracing": "qmc",
    "Physics cache": "physics",
    "Corrected cache": "cv",
    "Standard cache": "nrc",
    "Path tracing": "pt",
}


class Preview:
    def __init__(self, root, fastlight3=False):
        self.root = root
        self.running = True
        self.seed = 94
        self.renderer = None
        root.title("FastLight   /   Neural GI research preview")
        root.config(bg="#191a1b")
        root.resizable(False, False)
        self.w = min(640, max(320, root.winfo_screenheight() - 150))
        self.w = min(self.w, root.winfo_screenwidth() - 345)
        style = ttk.Style()
        style.theme_use("clam")
        style.configure(".", font=("Segoe UI", 10), padding=5)
        style.configure(
            "TButton",
            background="#383a3c",
            foreground="#fafafa",
            borderwidth=0,
            focuscolor="#ffbf73",
            padding=(8, 7),
        )
        style.map("TButton", background=[("active", "#525456")])
        style.map(
            "TCombobox",
            fieldbackground=[("readonly", "#303235")],
            foreground=[("readonly", "#f3f3f2")],
            selectbackground=[("readonly", "#303235")],
        )
        self.panel = tk.Frame(root, bg="#191a1b", padx=20, pady=12)
        self.panel.grid(row=0, column=1, sticky="nsew")
        self.canvas = tk.Canvas(
            root, width=self.w, height=self.w, bg="#202224", highlightthickness=0
        )
        self.canvas.grid(row=0, column=0, padx=(16, 0), pady=16)
        self.canvas.create_text(
            self.w / 2,
            self.w / 2,
            text="Starting CUDA…",
            fill="#dededc",
            font=("Segoe UI", 14),
        )

        def label(text, size=10, fg="#bfc1c3", pad=0):
            item = tk.Label(
                self.panel,
                text=text,
                bg="#191a1b",
                fg=fg,
                font=("Segoe UI", size),
                anchor="w",
                justify="left",
            )
            item.pack(fill="x", pady=(pad, 2))
            return item

        def combo(title, values):
            label(title, pad=6)
            box = ttk.Combobox(
                self.panel, width=24, state="readonly", values=list(values)
            )
            box.current(0)
            box.pack(fill="x")
            box.bind("<<ComboboxSelected>>", lambda e: self.reset())
            return box

        label("FastLight", 17, "#ffbf73")
        self.room = combo("Scene", ROOMS)
        self.mode = combo("Method", MODES)
        self.size = combo("Resolution", [512, 128, 256, 384, 768, 1024])
        self.spp = combo("Samples per frame", [4, 1, 2, 8, 16, 32])
        self.view = combo(
            "Display", ["Progressive", "Current frame", "Independent weight"]
        )
        self.view.bind("<<ComboboxSelected>>", lambda e: self.change_view())
        if fastlight3:
            self.mode.set("FastLight 3")
            self.spp.set("8")
            self.view.set("Current frame")
        self.warm = tk.BooleanVar(value=False)
        self.use_weights = tk.Checkbutton(
            self.panel,
            text="Use pretrained weights",
            command=self.reset,
            variable=self.warm,
            bg="#191a1b",
            fg="#f5f4f0",
            selectcolor="#343639",
            activebackground="#191a1b",
            activeforeground="#ffbf73",
            font=("Segoe UI", 10),
            anchor="w",
        )
        self.use_weights.pack(fill="x", pady=(6, 0))
        self.stats = label("Initialising…", 10, "#f5f4f0", 5)

        def button(text, command):
            b = ttk.Button(self.panel, text=text, command=command)
            b.pack(fill="x", pady=(5, 0))
            return b

        self.toggle_button = button("Pause", self.toggle)
        self.light = button("Move light", self.move_light)
        button("Restart", self.restart)
        button("Save PNG and linear RGB", self.export)
        button("Research results", self.open_report)
        self.notice = label(" ", 9, "#ffbf73", 4)
        self.reset()
        root.after(60, self.tick)

    def change_view(self):
        if self.third:
            # Progressive mode accumulates the two raw streams, not predictions.
            self.reset()
        else:
            self.redraw()

    def reset(self, keep=False):
        self.third = self.mode.get() in ("FastLight 3", "FastLight 3 raw")
        self.spp["values"] = [4, 6, 8, 12, 16, 24, 32] if self.third else [4, 1, 2, 8, 16, 32]
        if self.third and int(self.spp.get()) < 4:
            self.spp.set("8")
        if not keep:
            self.renderer = None
        self.image, self.last, self.count = None, None, 0
        self.running = True
        self.toggle_button.config(text="Pause")
        self.notice.config(text="Learned reconstruction" if self.mode.get() == "FastLight 3" else "")
        is_old = self.mode.get() in (
            "Physics cache",
            "Standard cache",
            "Corrected cache",
        )
        self.weights_available = (
            self.mode.get() in ("Research preview", "Preview + ReSTIR DI")
            and int(self.spp.get()) > 1
        )
        self.view["values"] = ["Progressive", "Current frame"] + (
            ["Independent weight"] if self.weights_available else []
        )
        if not self.weights_available and self.view.get() == "Independent weight":
            self.view.current(0)
        self.light.config(
            state="normal"
            if self.room.get() in ("Diffuse", "Cool light")
            else "disabled"
        )
        self.use_weights.config(state="normal" if is_old else "disabled")
        if not is_old:
            self.warm.set(False)

    def toggle(self):
        self.running = not self.running
        self.toggle_button.config(text="Pause" if self.running else "Resume")

    def move_light(self):
        self.room.set("Cool light" if self.room.get() == "Diffuse" else "Diffuse")
        if self.renderer is not None:
            self.renderer.scene = ROOMS[self.room.get()]
        # Clear only the image. Keep the optimizer and temporal reservoir.
        self.reset(keep=True)

    def restart(self):
        self.seed += 1
        self.reset()

    def tick(self):
        if self.running:
            try:
                self.step()
            except Exception as exc:
                self.toggle()
                self.notice.config(text="Render stopped")
                messagebox.showerror("FastLight", str(exc))
        self.root.after(2 if self.running else 100, self.tick)

    def step(self):
        from engine import Config, Renderer
        from metrics import OUT

        if self.renderer is None:
            c = Config(size=int(self.size.get()), spp=int(self.spp.get()), switch=0)
            weights = None
            if self.warm.get() and self.mode.get() != "Path tracing":
                import torch

                path = OUT / "pretrain" / "pretrained.pt"
                if not path.exists():
                    self.warm.set(False)
                    raise FileNotFoundError(
                        "Run pretrain.py to create the optional weights. Resume to start from random weights."
                    )
                weights = torch.load(path, weights_only=True)
            method = MODES[self.mode.get()]
            if self.third:
                from fastlight3.preview import Renderer as Third

                self.renderer = Third(
                    ROOMS[self.room.get()], c.size, c.spp, self.seed,
                    progressive=self.view.get() == "Progressive", raw=method == "unfiltered"
                )
            elif method in ("physics", "pt", "nrc", "cv"):
                self.renderer = Renderer(
                    ROOMS[self.room.get()], method, c, self.seed, weights
                )
            else:
                from study import create

                self.renderer = create(method, c.size, c.spp, 0)
                self.renderer.reset(ROOMS[self.room.get()], self.seed)
            self.pretrained = weights is not None or method == "reconstruct"
        rgb, self.last = self.renderer.render()
        self.current = rgb
        self.count += 1
        if self.image is None or self.third:
            self.image = rgb.astype(np.float64)
        else:
            self.image += (rgb - self.image) / self.count
        self.redraw()

    def redraw(self):
        from metrics import display

        if self.image is None:
            return
        view = self.view.get()
        r = self.last
        if view == "Independent weight" and self.weights_available:
            n = int(self.size.get())
            w = self.renderer.balance.view(n, n).cpu().numpy()
            self.weight_rgb = np.stack([w, np.sqrt(w) * 0.82, 1 - w], axis=2)
            pixels = self.weight_rgb
            line = "Blue  0%     /     Gold  100%"
        elif view == "Current frame":
            pixels = display(self.current)
            line = f"Frame {self.count}   /   {r['spp']} spp"
        else:
            pixels = display(self.image)
            line = f"{self.count * r['spp']:,} spp accumulated"
        pixels = np.rint(pixels * 255).astype(np.uint8)
        preview = Image.fromarray(pixels).resize(
            (self.w, self.w), Image.Resampling.BILINEAR
        )
        self.photo = ImageTk.PhotoImage(preview)
        self.canvas.delete("all")
        self.canvas.create_image(0, 0, anchor="nw", image=self.photo)
        self.stats.config(
            text=f"{line}\nLast frame   {r['total_ms']:.2f} ms\n"
            f"{r['rpp']:.1f} rays/px  ·  {r['training_ms']:.2f} ms train"
        )

    def export(self):
        if self.image is None:
            return
        from metrics import OUT, save

        stem = OUT / "captures" / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
        value = self.image if self.view.get() == "Progressive" else self.current
        save(stem, value.astype(np.float32))
        if self.view.get() == "Independent weight":
            Image.fromarray(np.rint(self.weight_rgb * 255).astype(np.uint8)).save(
                stem.with_name(stem.name + "-weight.png")
            )
        stem.with_suffix(".json").write_text(
            json.dumps(
                dict(
                    frames=self.count,
                    pretrained=self.pretrained,
                    last_frame=self.last,
                    method=self.mode.get(),
                    display=self.view.get(),
                ),
                indent=2,
            )
        )
        self.notice.config(text="Saved in outputs / captures")

    def open_report(self):
        path = Path(__file__).resolve().parent / "outputs" / "research" / "index.html"
        third_report = path.parents[1] / "fastlight3" / "index.html"
        if self.third and third_report.is_file():
            path = third_report
        if path.is_file():
            webbrowser.open(path.as_uri())
        else:
            self.notice.config(text="Run the benchmark first.")


if __name__ == "__main__":
    root = tk.Tk()
    app = Preview(root)
    root.mainloop()
