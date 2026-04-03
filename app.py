"""
app.py
------
Medical Image Denoising System — Main GUI Application

Entry point. Run with:  python app.py
Dependencies:           pip install numpy Pillow scipy

File structure:
    app.py          — this file, GUI and application logic
    filters.py      — Gaussian, Median, Salt-and-Pepper implementations
    metrics.py      — PSNR, SSIM, noise reduction, sharpness
    ai_diagnosis.py — Claude AI hypothetical diagnosis
    requirements.txt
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
import ai_diagnosis


# ── Colour palette ────────────────────────────────────────────────────────────

BG      = "#0D1117"   # page background
SURFACE = "#161B22"   # card surface
BORDER  = "#30363D"   # subtle border
ACCENT  = "#00B4D8"   # cyan — primary actions
GREEN   = "#06D6A0"   # mint — good results / denoised
AMBER   = "#FFB703"   # amber — warnings / metrics
TEXT    = "#E6EDF3"   # primary text
MUTED   = "#8B949E"   # secondary text
RED     = "#F85149"   # errors / bad ratings
AI_COL  = "#A78BFA"   # purple — AI diagnosis section

F_TITLE = ("Segoe UI", 20, "bold")
F_HEAD  = ("Segoe UI", 12, "bold")
F_BODY  = ("Segoe UI", 10)
F_MONO  = ("Consolas", 10)
F_SMALL = ("Segoe UI", 9)


# ── Filter definitions (display metadata only — logic lives in filters.py) ───

FILTER_META = {
    "Median Filter": {
        "desc": "Replaces each pixel with the median of its 3×3 neighbourhood. "
                "Best all-rounder for real X-rays and sensor speckle. Keeps edges sharp.",
        "recommended": True,
        "tag": "★ Recommended for X-rays",
    },
    "Gaussian Filter": {
        "desc": "Smooths noise using a Gaussian-weighted neighbourhood average (σ=1.2). "
                "Fast and effective for random noise. May soften very fine edges slightly.",
        "recommended": False,
        "tag": "Good for general random noise",
    },
    "Salt & Pepper Filter": {
        "desc": "Adds 5% salt-and-pepper noise then removes it with a median pass. "
                "Demonstrates the full noise→denoise cycle — ideal for presentations.",
        "recommended": False,
        "tag": "Shows full noise-removal cycle",
    },
}

FILTER_FN = {
    "Median Filter":         lambda img: filters.median(img),
    "Gaussian Filter":       lambda img: filters.gaussian(img),
    "Salt & Pepper Filter":  lambda img: filters.salt_and_pepper(img),
}


# ── Application ───────────────────────────────────────────────────────────────

class App(tk.Tk):

    def __init__(self):
        super().__init__()
        self.title("Medical Image Denoising System")
        self.configure(bg=BG)
        self.geometry("1160x820")
        self.minsize(900, 660)
        self.resizable(True, True)

        # State
        self.original_img    = None
        self.denoised_img    = None
        self.selected_filter = tk.StringVar(value="Median Filter")
        self._filename       = ""
        self._elapsed        = 0.0
        self._metrics        = {}
        self._diagnosis_text = ""

        self._build_styles()
        self._show_menu()

    # ── ttk styles ────────────────────────────────────────────────────────────

    def _build_styles(self):
        s = ttk.Style(self)
        s.theme_use("clam")
        s.configure("TFrame",       background=BG)
        s.configure("TLabel",       background=BG, foreground=TEXT, font=F_BODY)
        s.configure("TProgressbar", troughcolor=BORDER, background=ACCENT, thickness=5)
        s.configure("TScrollbar",   background=SURFACE, troughcolor=BG, bordercolor=BG,
                    arrowcolor=MUTED, darkcolor=SURFACE, lightcolor=SURFACE)

    # =========================================================================
    # SCREEN 1 — Menu
    # =========================================================================

    def _show_menu(self):
        self._clear()

        root = tk.Frame(self, bg=BG)
        root.pack(fill="both", expand=True)

        # ── Left sidebar ──────────────────────────────────────────────────────
        sidebar = tk.Frame(root, bg=SURFACE, width=280)
        sidebar.pack(side="left", fill="y")
        sidebar.pack_propagate(False)
        tk.Frame(sidebar, bg=ACCENT, height=4).pack(fill="x")

        sb_inner = tk.Frame(sidebar, bg=SURFACE)
        sb_inner.pack(fill="both", expand=True, padx=24, pady=32)

        # Icon
        icon = tk.Canvas(sb_inner, width=48, height=48,
                         bg=SURFACE, highlightthickness=0)
        icon.pack(anchor="w", pady=(0, 16))
        icon.create_oval(3, 3, 45, 45, outline=ACCENT, width=2)
        icon.create_line(24, 12, 24, 36, fill=ACCENT, width=2)
        icon.create_line(12, 24, 36, 24, fill=ACCENT, width=2)
        icon.create_oval(14, 14, 34, 34, outline=GREEN, width=1.5)

        tk.Label(sb_inner, text="Medical Image\nDenoising System",
                 font=("Segoe UI", 15, "bold"), bg=SURFACE, fg=TEXT,
                 justify="left").pack(anchor="w")

        tk.Frame(sb_inner, bg=BORDER, height=1).pack(fill="x", pady=16)

        tk.Label(sb_inner,
                 text="Upload a real medical scan — X-ray, CT, MRI, or dental — "
                      "and apply a denoising filter to reduce noise while "
                      "preserving diagnostic detail.\n\n"
                      "The AI will then provide a hypothetical educational "
                      "analysis of the image.",
                 font=F_SMALL, bg=SURFACE, fg=MUTED,
                 wraplength=215, justify="left").pack(anchor="w")

        tk.Frame(sb_inner, bg=BORDER, height=1).pack(fill="x", pady=16)

        # Metric legend
        for sym, col, tip in [
            ("PSNR",  ACCENT, "Signal quality in dB — higher is better"),
            ("SSIM",  GREEN,  "Structure preserved [0-1] — closer to 1 is better"),
            ("NR %",  AMBER,  "Noise variance removed"),
            ("AI",    AI_COL, "Hypothetical AI diagnostic suggestion"),
        ]:
            row = tk.Frame(sb_inner, bg=SURFACE)
            row.pack(anchor="w", pady=2)
            tk.Label(row, text="●", font=F_SMALL, bg=SURFACE, fg=col).pack(side="left")
            tk.Label(row, text=f"  {sym} — {tip}", font=F_SMALL, bg=SURFACE,
                     fg=MUTED, wraplength=190, justify="left").pack(side="left")

        tk.Label(sb_inner, text="v3.0  ·  numpy · scipy · Claude AI",
                 font=F_SMALL, bg=SURFACE, fg=BORDER).pack(side="bottom", anchor="w")

        # ── Right panel ───────────────────────────────────────────────────────
        right = tk.Frame(root, bg=BG)
        right.pack(side="left", fill="both", expand=True, padx=40, pady=40)

        tk.Label(right, text="Choose a Filter",
                 font=F_TITLE, bg=BG, fg=TEXT).pack(anchor="w")
        tk.Label(right,
                 text="Select one of the three filters below, then upload your image.",
                 font=F_SMALL, bg=BG, fg=MUTED).pack(anchor="w", pady=(4, 20))

        # Filter cards
        self._cards_host = tk.Frame(right, bg=BG)
        self._cards_host._cards = []
        self._cards_host.pack(fill="x")

        for name, meta in FILTER_META.items():
            self._make_filter_card(self._cards_host, name, meta)

        # Upload button
        tk.Button(
            right,
            text="Upload Image & Denoise  →",
            font=("Segoe UI", 11, "bold"),
            bg=ACCENT, fg="#000000",
            activebackground=GREEN, activeforeground="#000000",
            relief="flat", cursor="hand2", pady=12,
            command=self._upload,
        ).pack(fill="x", pady=(20, 0))

        tk.Label(right, text="PNG · JPG · BMP · TIFF — auto-converted to grayscale",
                 font=F_SMALL, bg=BG, fg=MUTED).pack(anchor="w", pady=(6, 0))

    def _make_filter_card(self, host, name, meta):
        is_rec = meta["recommended"]

        outer = tk.Frame(host, bg=ACCENT if is_rec else BORDER, padx=1, pady=1)
        outer.pack(fill="x", pady=(0, 8))

        card = tk.Frame(outer, bg=SURFACE, cursor="hand2")
        card.pack(fill="x")
        card._name = name

        def select(e=None, n=name):
            self.selected_filter.set(n)
            self._refresh_cards()

        card.bind("<Button-1>", select)

        inner = tk.Frame(card, bg=SURFACE)
        inner.pack(fill="x", padx=16, pady=12)
        inner.bind("<Button-1>", select)

        top = tk.Frame(inner, bg=SURFACE)
        top.pack(fill="x")
        top.bind("<Button-1>", select)

        tk.Radiobutton(top, variable=self.selected_filter, value=name,
                       bg=SURFACE, activebackground=SURFACE,
                       selectcolor=SURFACE, cursor="hand2",
                       command=self._refresh_cards).pack(side="left")

        tk.Label(top, text=name, font=F_HEAD,
                 bg=SURFACE, fg=TEXT).pack(side="left", padx=(4, 12))

        tk.Label(top, text=meta["tag"], font=F_SMALL,
                 bg=SURFACE, fg=GREEN if is_rec else MUTED).pack(side="left")

        desc_frame = tk.Frame(inner, bg=SURFACE)
        desc_frame.pack(fill="x")

        card._desc = tk.Label(desc_frame, text=meta["desc"],
                              font=F_SMALL, bg=SURFACE, fg=MUTED,
                              wraplength=560, justify="left")

        host._cards.append((name, outer, card))
        self._refresh_card(name, outer, card)

    def _refresh_cards(self):
        for name, outer, card in self._cards_host._cards:
            self._refresh_card(name, outer, card)

    def _refresh_card(self, name, outer, card):
        sel    = self.selected_filter.get() == name
        is_rec = FILTER_META[name]["recommended"]
        bg     = "#1C2430" if sel else SURFACE
        outer.config(bg=ACCENT if (sel or is_rec) else BORDER)
        card.config(bg=bg)
        self._deep_bg(card, bg)
        if hasattr(card, "_desc"):
            if sel:
                card._desc.pack(pady=(6, 0), anchor="w")
            else:
                card._desc.pack_forget()

    def _deep_bg(self, widget, color):
        try:
            widget.config(bg=color)
        except Exception:
            pass
        for child in widget.winfo_children():
            self._deep_bg(child, color)

    # =========================================================================
    # Upload & pipeline
    # =========================================================================

    def _upload(self):
        paths = filedialog.askopenfilenames(
            title="Select Medical Image",
            filetypes=[("Images", "*.png *.jpg *.jpeg *.bmp *.tif *.tiff"),
                       ("All files", "*.*")]
        )
        if not paths:
            return
        try:
            self.original_img = np.array(
                Image.open(paths[0]).convert("L")
            )
            self._filename = os.path.basename(paths[0])
        except Exception as e:
            messagebox.showerror("Load Error", str(e))
            return

        self._show_progress()
        threading.Thread(target=self._pipeline, daemon=True).start()

    def _show_progress(self):
        self._clear()
        frame = tk.Frame(self, bg=BG)
        frame.pack(fill="both", expand=True)

        box = tk.Frame(frame, bg=SURFACE)
        box.place(relx=0.5, rely=0.5, anchor="center", width=460, height=180)

        tk.Label(box, text="Processing…", font=F_TITLE,
                 bg=SURFACE, fg=TEXT).pack(pady=(24, 4))
        tk.Label(box, text=self._filename, font=F_SMALL,
                 bg=SURFACE, fg=MUTED).pack()
        tk.Label(box, text=self.selected_filter.get(),
                 font=F_SMALL, bg=SURFACE, fg=ACCENT).pack(pady=(4, 12))

        self._prog_var = tk.DoubleVar(value=0)
        ttk.Progressbar(box, variable=self._prog_var, maximum=100,
                        mode="determinate", length=360).pack(pady=4)

        self._prog_label = tk.Label(box, text="Loading image…",
                                    font=F_SMALL, bg=SURFACE, fg=MUTED)
        self._prog_label.pack(pady=(8, 0))

    def _set_prog(self, pct, msg):
        self._prog_var.set(pct)
        self._prog_label.config(text=msg)
        self.update_idletasks()

    def _pipeline(self):
        try:
            orig = self.original_img

            self._set_prog(20, "Applying filter…")
            fn = FILTER_FN[self.selected_filter.get()]
            t0 = time.time()
            denoised = fn(orig.astype(float)).astype(np.uint8)
            self._elapsed = time.time() - t0
            self.denoised_img = denoised

            self._set_prog(50, "Computing metrics…")
            self._metrics = {
                "psnr":    metrics.psnr(orig, denoised),
                "ssim":    metrics.ssim(orig, denoised),
                "nr":      metrics.noise_reduction(orig, denoised),
                "sharp":   metrics.sharpness_change(orig, denoised),
            }

            self._set_prog(70, "Getting AI diagnosis…")
            result = ai_diagnosis.get_diagnosis(denoised)
            if result["success"]:
                self._diagnosis_text = result["text"]
            else:
                self._diagnosis_text = f"[AI unavailable]\n\n{result['error']}"

            self._set_prog(100, "Done!")
            time.sleep(0.2)
            self.after(0, self._show_results)

        except Exception as e:
            self.after(0, lambda: messagebox.showerror("Error", str(e)))
            self.after(0, self._show_menu)

    # =========================================================================
    # SCREEN 2 — Results
    # =========================================================================

    def _show_results(self):
        self._clear()

        # ── Top bar ───────────────────────────────────────────────────────────
        bar = tk.Frame(self, bg=SURFACE, height=48)
        bar.pack(fill="x")
        bar.pack_propagate(False)
        tk.Frame(bar, bg=ACCENT, width=4).pack(side="left", fill="y")
        tk.Label(bar, text="Medical Image Denoising System",
                 font=F_HEAD, bg=SURFACE, fg=TEXT).pack(side="left", padx=16)
        tk.Label(bar, text=f"  {self.selected_filter.get()}  ·  {self._filename}",
                 font=F_SMALL, bg=SURFACE, fg=MUTED).pack(side="left")

        tk.Button(bar, text="← New Image", font=F_SMALL,
                  bg=SURFACE, fg=MUTED, activebackground=BORDER,
                  activeforeground=TEXT, relief="flat", cursor="hand2",
                  padx=14, command=self._show_menu
                  ).pack(side="right", padx=10, pady=8)

        tk.Button(bar, text="⬇  Save Denoised", font=F_SMALL,
                  bg=ACCENT, fg="#000000", activebackground=GREEN,
                  activeforeground="#000000", relief="flat",
                  cursor="hand2", padx=14, command=self._save
                  ).pack(side="right", padx=4, pady=8)

        # ── Scrollable body ───────────────────────────────────────────────────
        sc = tk.Canvas(self, bg=BG, highlightthickness=0)
        sb = ttk.Scrollbar(self, orient="vertical", command=sc.yview)
        sc.configure(yscrollcommand=sb.set)
        sb.pack(side="right", fill="y")
        sc.pack(fill="both", expand=True)

        body = tk.Frame(sc, bg=BG)
        wid  = sc.create_window((0, 0), window=body, anchor="nw")

        body.bind("<Configure>",
                  lambda e: sc.configure(scrollregion=sc.bbox("all")))
        sc.bind("<Configure>",
                lambda e: sc.itemconfig(wid, width=e.width))
        sc.bind_all("<MouseWheel>",
                    lambda e: sc.yview_scroll(-1 * (e.delta // 120), "units"))

        pad = tk.Frame(body, bg=BG)
        pad.pack(fill="both", expand=True, padx=28, pady=20)

        # ── 1. Image comparison ───────────────────────────────────────────────
        row = tk.Frame(pad, bg=BG)
        row.pack(fill="x", pady=(0, 16))
        row.columnconfigure(0, weight=1)
        row.columnconfigure(1, weight=1)

        self._img_panel(row, 0, "Original Image",
                        self.original_img, MUTED, "Uploaded — unmodified")
        self._img_panel(row, 1, "Denoised Output",
                        self.denoised_img, GREEN,
                        f"After {self.selected_filter.get()}")

        # ── 2. Metrics ────────────────────────────────────────────────────────
        self._metrics_section(pad)

        # ── 3. AI Diagnosis ───────────────────────────────────────────────────
        self._diagnosis_section(pad)

    # ── Image panel ───────────────────────────────────────────────────────────

    def _img_panel(self, parent, col, title, arr, accent, sub=""):
        card = tk.Frame(parent, bg=SURFACE)
        card.grid(row=0, column=col, sticky="nsew",
                  padx=(0, 8) if col == 0 else (8, 0))

        tk.Frame(card, bg=accent, height=3).pack(fill="x")

        hdr = tk.Frame(card, bg=SURFACE)
        hdr.pack(fill="x", padx=14, pady=(10, 0))
        tk.Label(hdr, text=title, font=F_HEAD,
                 bg=SURFACE, fg=TEXT).pack(side="left")
        if sub:
            tk.Label(hdr, text=sub, font=F_SMALL,
                     bg=SURFACE, fg=MUTED).pack(side="left", padx=(8, 0))

        pil   = Image.fromarray(arr.astype(np.uint8))
        pil   = pil.resize((430, 360), Image.LANCZOS)
        photo = ImageTk.PhotoImage(pil)
        lbl   = tk.Label(card, image=photo, bg=SURFACE)
        lbl.image = photo
        lbl.pack(padx=14, pady=(8, 0))

        # Pixel stats strip
        stats = tk.Frame(card, bg="#0A0E14")
        stats.pack(fill="x", padx=14, pady=(6, 12))
        for label, val in [("min",  int(arr.min())),
                            ("max",  int(arr.max())),
                            ("mean", f"{arr.mean():.1f}"),
                            ("std",  f"{arr.std():.1f}")]:
            cell = tk.Frame(stats, bg="#0A0E14")
            cell.pack(side="left", padx=(0, 18), pady=6)
            tk.Label(cell, text=label, font=F_SMALL,
                     bg="#0A0E14", fg=MUTED).pack()
            tk.Label(cell, text=str(val),
                     font=("Consolas", 11, "bold"),
                     bg="#0A0E14", fg=accent).pack()

    # ── Metrics section ───────────────────────────────────────────────────────

    def _metrics_section(self, parent):
        card = tk.Frame(parent, bg=SURFACE)
        card.pack(fill="x", pady=(0, 14))
        tk.Frame(card, bg=ACCENT, height=3).pack(fill="x")

        inner = tk.Frame(card, bg=SURFACE)
        inner.pack(fill="x", padx=20, pady=16)

        tk.Label(inner, text="Quality Metrics",
                 font=F_HEAD, bg=SURFACE, fg=TEXT).pack(anchor="w", pady=(0, 12))

        m = self._metrics
        sharp_pct = m["sharp"]

        rows = [
            ("PSNR",
             f"{m['psnr']:.2f} dB",
             "How close denoised pixels are to the original",
             ">35 dB excellent",
             "Excellent" if m["psnr"] > 35 else "Good" if m["psnr"] > 30 else "Fair"),

            ("SSIM",
             f"{m['ssim']:.4f}",
             "How much structural detail was preserved",
             ">0.95 excellent",
             "Excellent" if m["ssim"] > 0.95 else "Good" if m["ssim"] > 0.90 else "Fair"),

            ("Noise Removed",
             f"{m['nr']:.1f}%",
             "Reduction in pixel variance (proxy for noise)",
             "5-25% typical",
             "Good" if 5 <= m["nr"] <= 30 else "Low" if m["nr"] < 5 else "High"),

            ("Sharpness",
             f"{sharp_pct:+.1f}%",
             "Edge detail retained after filtering",
             "> -20% is fine",
             "Good" if sharp_pct > -20 else "Fair" if sharp_pct > -35 else "Blurred"),

            ("Time",
             f"{self._elapsed:.3f} s",
             "Processing time",
             "—", "—"),
        ]

        rating_col = {
            "Excellent": GREEN, "Good": ACCENT, "Fair": AMBER,
            "Low": AMBER, "High": AMBER, "Blurred": RED, "—": MUTED
        }

        grid = tk.Frame(inner, bg=SURFACE)
        grid.pack(fill="x")

        for ci, h in enumerate(["Metric", "Value", "Meaning", "Threshold", "Rating"]):
            tk.Label(grid, text=h, font=("Segoe UI", 9, "bold"),
                     bg=SURFACE, fg=MUTED).grid(
                row=0, column=ci, sticky="w", padx=(0, 24), pady=(0, 6))

        for ri, (metric, val, meaning, thr, rating) in enumerate(rows):
            r = ri + 1
            tk.Label(grid, text=metric, font=F_MONO,
                     bg=SURFACE, fg=TEXT).grid(row=r, column=0, sticky="w", padx=(0, 24), pady=3)
            tk.Label(grid, text=val, font=("Consolas", 10, "bold"),
                     bg=SURFACE, fg=ACCENT).grid(row=r, column=1, sticky="w", padx=(0, 24))
            tk.Label(grid, text=meaning, font=F_SMALL,
                     bg=SURFACE, fg=MUTED).grid(row=r, column=2, sticky="w", padx=(0, 24))
            tk.Label(grid, text=thr, font=F_SMALL,
                     bg=SURFACE, fg=MUTED).grid(row=r, column=3, sticky="w", padx=(0, 24))
            tk.Label(grid, text=rating, font=("Segoe UI", 9, "bold"),
                     bg=SURFACE, fg=rating_col.get(rating, MUTED)
                     ).grid(row=r, column=4, sticky="w")

        # One-line process note
        note = self._process_note()
        tk.Frame(inner, bg=BORDER, height=1).pack(fill="x", pady=(12, 8))
        tk.Label(inner, text=note, font=F_SMALL, bg=SURFACE, fg=MUTED,
                 wraplength=900, justify="left").pack(anchor="w")

    def _process_note(self):
        m = self._metrics
        f = self.selected_filter.get()
        psnr_word  = "excellent" if m["psnr"] > 35 else "good" if m["psnr"] > 30 else "moderate"
        ssim_word  = "well preserved" if m["ssim"] > 0.90 else "partially softened"
        sharp_word = "sharpness is retained" if m["sharp"] > -20 else "some softening occurred"
        return (f"{f} achieved {psnr_word} PSNR of {m['psnr']:.1f} dB. "
                f"Structural detail is {ssim_word} (SSIM {m['ssim']:.3f}). "
                f"{m['nr']:.1f}% of noise variance was removed. "
                f"Edge {sharp_word} ({m['sharp']:+.1f}%).")

    # ── AI Diagnosis section ──────────────────────────────────────────────────

    def _diagnosis_section(self, parent):
        card = tk.Frame(parent, bg=SURFACE)
        card.pack(fill="x", pady=(0, 24))
        tk.Frame(card, bg=AI_COL, height=3).pack(fill="x")

        inner = tk.Frame(card, bg=SURFACE)
        inner.pack(fill="x", padx=20, pady=16)

        # Header row
        hdr = tk.Frame(inner, bg=SURFACE)
        hdr.pack(fill="x", pady=(0, 2))
        tk.Label(hdr, text="AI Diagnostic Suggestion",
                 font=F_HEAD, bg=SURFACE, fg=TEXT).pack(side="left")
        tk.Label(hdr,
                 text="  ·  Hypothetical educational analysis only — not a medical diagnosis",
                 font=F_SMALL, bg=SURFACE, fg=AI_COL).pack(side="left")

        # Disclaimer banner
        disc = tk.Frame(inner, bg="#1a1030")
        disc.pack(fill="x", pady=(0, 10))
        tk.Label(disc,
                 text="⚠  This AI analysis is for educational and demonstration purposes only. "
                      "It does not constitute medical advice. Always consult a qualified physician.",
                 font=F_SMALL, bg="#1a1030", fg=AI_COL,
                 wraplength=860, justify="left").pack(padx=12, pady=8)

        # Diagnosis text box
        tb = tk.Text(inner, font=F_MONO, bg="#0A0E14", fg=TEXT,
                     relief="flat", bd=0, height=12, wrap="word",
                     selectbackground=BORDER)
        tb.insert("1.0", self._diagnosis_text)
        tb.config(state="disabled")
        tb.pack(fill="x")

    # ── Helpers ───────────────────────────────────────────────────────────────

    def _save(self):
        path = filedialog.asksaveasfilename(
            defaultextension=".png",
            filetypes=[("PNG", "*.png"), ("JPEG", "*.jpg")],
            title="Save Denoised Image"
        )
        if path:
            Image.fromarray(self.denoised_img).save(path)
            messagebox.showinfo("Saved", f"Saved to:\n{path}")

    def _clear(self):
        for w in self.winfo_children():
            w.destroy()


# ── Entry point ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    app = App()
    app.mainloop()
