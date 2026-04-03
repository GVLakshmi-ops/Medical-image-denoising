"""
app.py
------
Medical Image Denoising System — Main GUI Application

Run with:  python app.py
"""

import tkinter as tk
from tkinter import ttk, filedialog, messagebox
import threading
import time
import numpy as np
from PIL import Image, ImageTk
import os

import filters
import metrics


# ── Colour palette ────────────────────────────────────────────────────────────

BG      = "#0D1117"
SURFACE = "#161B22"
BORDER  = "#30363D"
ACCENT  = "#00B4D8"
GREEN   = "#06D6A0"
AMBER   = "#FFB703"
TEXT    = "#E6EDF3"
MUTED   = "#8B949E"
RED     = "#F85149"
AI_COL  = "#A78BFA"

F_TITLE = ("Segoe UI", 20, "bold")
F_HEAD  = ("Segoe UI", 12, "bold")
F_BODY  = ("Segoe UI", 10)
F_MONO  = ("Consolas", 10)
F_SMALL = ("Segoe UI", 9)


# ── Filters ───────────────────────────────────────────────────────────────────

FILTER_META = {
    "Median Filter": {"desc": "Best for medical images.", "recommended": True, "tag": "★ Recommended"},
    "Gaussian Filter": {"desc": "Smooths random noise.", "recommended": False, "tag": "General use"},
    "Salt & Pepper Filter": {"desc": "Noise simulation + removal.", "recommended": False, "tag": "Demo"},
}

FILTER_FN = {
    "Median Filter": lambda img: filters.median(img),
    "Gaussian Filter": lambda img: filters.gaussian(img),
    "Salt & Pepper Filter": lambda img: filters.salt_and_pepper(img),
}


# ── App ───────────────────────────────────────────────────────────────────────

class App(tk.Tk):

    def __init__(self):
        super().__init__()
        self.title("Medical Image Denoising System")
        self.configure(bg=BG)
        self.geometry("1100x800")

        self.original_img = None
        self.denoised_img = None
        self.selected_filter = tk.StringVar(value="Median Filter")
        self._metrics = {}
        self._elapsed = 0.0
        self._filename = ""

        self._build_styles()
        self._show_menu()

    def _build_styles(self):
        s = ttk.Style(self)
        s.theme_use("clam")
        s.configure("TFrame", background=BG)
        s.configure("TLabel", background=BG, foreground=TEXT)

    # ── MENU ─────────────────────────────────────────────────────────────────

    def _show_menu(self):
        self._clear()

        frame = tk.Frame(self, bg=BG)
        frame.pack(fill="both", expand=True, padx=40, pady=40)

        tk.Label(frame, text="Choose Filter", font=F_TITLE, bg=BG, fg=TEXT).pack(anchor="w")

        for name in FILTER_META:
            tk.Radiobutton(
                frame, text=name, variable=self.selected_filter,
                value=name, bg=BG, fg=TEXT, selectcolor=SURFACE
            ).pack(anchor="w", pady=4)

        tk.Button(
            frame, text="Upload Image & Denoise",
            bg=ACCENT, fg="black", command=self._upload
        ).pack(pady=20)

    # ── PIPELINE ─────────────────────────────────────────────────────────────

    def _upload(self):
        path = filedialog.askopenfilename()
        if not path:
            return

        try:
            self.original_img = np.array(Image.open(path).convert("L"))
            self._filename = os.path.basename(path)
        except Exception as e:
            messagebox.showerror("Error", str(e))
            return

        self._show_progress()
        threading.Thread(target=self._pipeline, daemon=True).start()

    def _show_progress(self):
        self._clear()
        tk.Label(self, text="Processing...", bg=BG, fg=TEXT, font=F_TITLE).pack(pady=50)

    def _pipeline(self):
        try:
            orig = self.original_img

            fn = FILTER_FN[self.selected_filter.get()]
            t0 = time.time()
            denoised = fn(orig.astype(float)).astype(np.uint8)
            self._elapsed = time.time() - t0
            self.denoised_img = denoised

            self._metrics = {
                "psnr": metrics.psnr(orig, denoised),
                "ssim": metrics.ssim(orig, denoised),
                "nr": metrics.noise_reduction(orig, denoised),
                "sharp": metrics.sharpness_change(orig, denoised),
            }

            self.after(0, self._show_results)

        except Exception as e:
            self.after(0, lambda: messagebox.showerror("Error", str(e)))

    # ── RESULTS ──────────────────────────────────────────────────────────────

    def _show_results(self):
        self._clear()

        frame = tk.Frame(self, bg=BG)
        frame.pack(fill="both", expand=True, padx=20, pady=20)

        tk.Label(frame, text="Results", font=F_TITLE, bg=BG, fg=TEXT).pack()

        row = tk.Frame(frame, bg=BG)
        row.pack()

        self._img_panel(row, self.original_img, "Original")
        self._img_panel(row, self.denoised_img, "Denoised")

        self._metrics_section(frame)

    def _img_panel(self, parent, arr, title):
        card = tk.Frame(parent, bg=SURFACE)
        card.pack(side="left", padx=10)

        tk.Label(card, text=title, bg=SURFACE, fg=TEXT).pack()

        img = Image.fromarray(arr)
        img.thumbnail((300, 300))
        photo = ImageTk.PhotoImage(img)

        lbl = tk.Label(card, image=photo)
        lbl.image = photo
        lbl.pack()

    # ── METRICS ──────────────────────────────────────────────────────────────

    def _metrics_section(self, parent):
        m = self._metrics

        text = (
            f"PSNR: {m['psnr']:.2f} dB\n"
            f"SSIM: {m['ssim']:.4f}\n"
            f"Noise Reduction: {m['nr']:.1f}%\n"
            f"Sharpness Change: {m['sharp']:.1f}%\n"
            f"Time: {self._elapsed:.3f}s"
        )

        tk.Label(parent, text=text, bg=BG, fg=TEXT, font=F_BODY).pack(pady=10)

        # ✅ Disclaimer (kept)
        disc = tk.Frame(parent, bg="#1a1030")
        disc.pack(fill="x", pady=10)

        tk.Label(
            disc,
            text="⚠ This analysis is for educational purposes only. "
                 "It is NOT medical advice. Consult a qualified doctor.",
            bg="#1a1030",
            fg=AI_COL,
            wraplength=800,
            justify="left"
        ).pack(padx=10, pady=8)

    # ── HELPERS ──────────────────────────────────────────────────────────────

    def _clear(self):
        for w in self.winfo_children():
            w.destroy()


# ── ENTRY ────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    app = App()
    app.mainloop()