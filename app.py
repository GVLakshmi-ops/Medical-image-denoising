"""
app.py
------
Medical Image Denoising System — Main GUI Application

Entry point. Run with:  python app.py
Dependencies:           pip install numpy Pillow scipy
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


# ── Filter definitions ────────────────────────────────────────────────────────

FILTER_META = {
    "Median Filter": {
        "desc": "Replaces each pixel with the median of its 3×3 neighbourhood.",
        "recommended": True,
        "tag": "★ Recommended for X-rays",
    },
    "Gaussian Filter": {
        "desc": "Smooths noise using Gaussian averaging.",
        "recommended": False,
        "tag": "Good for general noise",
    },
    "Salt & Pepper Filter": {
        "desc": "Adds and removes salt-and-pepper noise.",
        "recommended": False,
        "tag": "Demonstration filter",
    },
}

FILTER_FN = {
    "Median Filter": lambda img: filters.median(img),
    "Gaussian Filter": lambda img: filters.gaussian(img),
    "Salt & Pepper Filter": lambda img: filters.salt_and_pepper(img),
}


# ── Application ───────────────────────────────────────────────────────────────

class App(tk.Tk):

    def __init__(self):
        super().__init__()
        self.title("Medical Image Denoising System")
        self.configure(bg=BG)
        self.geometry("1160x820")

        self.original_img    = None
        self.denoised_img    = None
        self.selected_filter = tk.StringVar(value="Median Filter")
        self._filename       = ""
        self._elapsed        = 0.0
        self._metrics        = {}
        self._diagnosis_text = ""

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

        root = tk.Frame(self, bg=BG)
        root.pack(fill="both", expand=True)

        tk.Label(root, text="Choose a Filter", font=F_TITLE,
                 bg=BG, fg=TEXT).pack(pady=20)

        for name in FILTER_META:
            tk.Radiobutton(root, text=name,
                           variable=self.selected_filter,
                           value=name,
                           bg=BG, fg=TEXT,
                           selectcolor=SURFACE).pack(anchor="w", padx=40)

        tk.Button(root, text="Upload Image & Denoise",
                  bg=ACCENT, fg="black",
                  command=self._upload).pack(pady=20)

    # ── Upload & pipeline ─────────────────────────────────────────────────────

    def _upload(self):
        paths = filedialog.askopenfilenames()
        if not paths:
            return
        try:
            self.original_img = np.array(Image.open(paths[0]).convert("L"))
            self._filename = os.path.basename(paths[0])
        except Exception as e:
            messagebox.showerror("Load Error", str(e))
            return

        self._show_progress()
        threading.Thread(target=self._pipeline, daemon=True).start()

    def _show_progress(self):
        self._clear()
        tk.Label(self, text="Processing…", font=F_TITLE,
                 bg=BG, fg=TEXT).pack(pady=100)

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

        tk.Label(frame, text="Results", font=F_TITLE,
                 bg=BG, fg=TEXT).pack()

        row = tk.Frame(frame, bg=BG)
        row.pack()

        self._img_panel(row, self.original_img, "Original Image")
        self._img_panel(row, self.denoised_img, "Denoised Output")

        self._metrics_section(frame)

    def _img_panel(self, parent, arr, title):
        card = tk.Frame(parent, bg=SURFACE)
        card.pack(side="left", padx=10)

        tk.Label(card, text=title, bg=SURFACE, fg=TEXT).pack()

        pil = Image.fromarray(arr.astype(np.uint8))
        pil.thumbnail((400, 350))
        photo = ImageTk.PhotoImage(pil)

        lbl = tk.Label(card, image=photo, bg=SURFACE)
        lbl.image = photo
        lbl.pack()

    # ── Metrics ──────────────────────────────────────────────────────────────

    def _metrics_section(self, parent):
        m = self._metrics

        text = (
            f"PSNR: {m['psnr']:.2f} dB\n"
            f"SSIM: {m['ssim']:.4f}\n"
            f"Noise Removed: {m['nr']:.1f}%\n"
            f"Sharpness: {m['sharp']:.1f}%\n"
            f"Time: {self._elapsed:.3f}s"
        )

        tk.Label(parent, text=text, font=F_BODY,
                 bg=BG, fg=TEXT).pack(pady=10)

        note = self._process_note()
        tk.Label(parent, text=note, font=F_SMALL,
                 bg=BG, fg=MUTED, wraplength=900,
                 justify="left").pack()

        # Disclaimer banner
        disc = tk.Frame(parent, bg="#1a1030")
        disc.pack(fill="x", pady=10)

        tk.Label(
            disc,
            text="⚠  This analysis is for educational and demonstration purposes only. "
                 "It does not constitute medical advice. Always consult a qualified physician.",
            font=F_SMALL,
            bg="#1a1030",
            fg=AI_COL,
            wraplength=860,
            justify="left"
        ).pack(padx=12, pady=8)

    def _process_note(self):
        m = self._metrics
        f = self.selected_filter.get()
        return (f"{f} achieved PSNR of {m['psnr']:.1f} dB. "
                f"SSIM is {m['ssim']:.3f}. "
                f"{m['nr']:.1f}% noise removed. "
                f"Sharpness change {m['sharp']:+.1f}%.")

    # ── Helpers ──────────────────────────────────────────────────────────────

    def _clear(self):
        for w in self.winfo_children():
            w.destroy()


# ── Entry point ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    app = App()
    app.mainloop()
