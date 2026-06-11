#!/usr/bin/env python3
"""Modern CustomTkinter interface for the resumable Gemini annotator."""

from __future__ import annotations

import json
import queue
import re
import threading
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk
from typing import Any

import customtkinter as ctk

from .config import (
    BACKENDS,
    DEFAULT_BACKEND,
    ConfigError,
    clear_api_key,
    has_api_key,
    key_source,
    store_api_key,
)
from .core import (
    DEFAULT_PROCESS_MODEL,
    DEFAULT_REWRITE_MODEL,
    MediaItem,
    RateLimitReached,
    annotate_item,
    append_jsonl,
    configure_state,
    discover_media,
    item_key,
    load_jsonl_by_filename,
    load_labels,
    load_state,
    make_client,
    rewrite_instruction,
    save_state,
    today_key,
)
from .embedder import (
    EmbedSkipped,
    append_embedding_jsonl,
    discover_files,
    embed_file,
    file_key,
    load_embeddings_jsonl,
    load_labels_lenient,
    make_embed_client,
    umap_cache_path,
    visualize_embeddings,
)

ctk.set_appearance_mode("system")
ctk.set_default_color_theme("blue")


class AnnotatorApp(ctk.CTk):
    def __init__(self) -> None:
        super().__init__()
        self.title("mLLM Annotator")
        self.geometry("1280x880")
        self.minsize(1000, 700)

        self.event_queue: queue.Queue[tuple[str, Any]] = queue.Queue()
        self.worker_thread: threading.Thread | None = None
        self.stop_event = threading.Event()
        self.row_payloads: dict[str, dict[str, Any]] = {}

        # ── Embed tab state ──────────────────────────────────────────────────
        self.embed_folder_var = tk.StringVar()
        self.embed_labels_csv_var = tk.StringVar()
        self.embed_media_type_var = tk.StringVar(value="audio")
        self.embed_recursive_var = tk.BooleanVar(value=False)
        self.embed_output_var = tk.StringVar()
        self.embed_progress_var = tk.DoubleVar(value=0)
        self.embed_status_var = tk.StringVar(value="Choose a folder to embed.")
        self.embed_worker_thread: threading.Thread | None = None
        self.embed_stop_event = threading.Event()
        self.embed_event_queue: queue.Queue[tuple[str, Any]] = queue.Queue()
        self._embed_canvas_widget: Any = None  # matplotlib FigureCanvasTkAgg
        self._embed_toolbar: Any = None  # matplotlib NavigationToolbar2Tk

        self.input_folder_var = tk.StringVar()
        self.labels_csv_var = tk.StringVar()
        self.media_type_var = tk.StringVar(value="audio")
        self.recursive_var = tk.BooleanVar(value=False)
        self.rewrite_var = tk.BooleanVar(value=True)
        self.daily_limit_var = tk.StringVar(value="500")
        self.rewrite_daily_limit_var = tk.StringVar(value="20")
        self.output_file_var = tk.StringVar()
        self.state_file_var = tk.StringVar()
        self.progress_var = tk.DoubleVar(value=0)
        self.status_var = tk.StringVar(value="Choose a folder, preview files, then start.")

        self._settings_win: ctk.CTkToplevel | None = None

        self._build_treeview_style()
        self._build_layout()
        self.after(100, self._poll_events)
        self.after(100, self._embed_poll_events)
        # First launch: if no backend key is configured, open the dialog once.
        self.after(400, self._maybe_prompt_first_launch)

    def _build_treeview_style(self) -> None:
        """Style the ttk Treeview to match the modern theme."""
        style = ttk.Style(self)
        style.theme_use("clam")
        bg = self._apply_appearance_mode(("#ffffff", "#2b2b2b"))
        fg = self._apply_appearance_mode(("#1a1a2e", "#e0e0e0"))
        sel_bg = self._apply_appearance_mode(("#3b8ed0", "#1f6aa5"))
        header_bg = self._apply_appearance_mode(("#f0f0f0", "#333333"))
        style.configure(
            "Treeview",
            background=bg,
            foreground=fg,
            fieldbackground=bg,
            rowheight=34,
            font=("Segoe UI", 12),
            borderwidth=0,
        )
        style.configure(
            "Treeview.Heading",
            background=header_bg,
            foreground=fg,
            font=("Segoe UI", 12, "bold"),
            relief="flat",
        )
        style.map(
            "Treeview",
            background=[("selected", sel_bg)],
            foreground=[("selected", "#ffffff")],
        )
        style.map(
            "Treeview.Heading",
            background=[("active", sel_bg)],
            foreground=[("active", "#ffffff")],
        )

    def _build_layout(self) -> None:
        self.columnconfigure(0, weight=1)
        self.rowconfigure(1, weight=1)

        # ── Top bar (persistent, above the tabs) ─────────────────────────────
        topbar = ctk.CTkFrame(self, corner_radius=0, height=44)
        topbar.grid(row=0, column=0, sticky="ew")
        topbar.grid_propagate(False)
        self.set_key_button = ctk.CTkButton(
            topbar,
            text="Set API Key",
            width=110,
            height=28,
            command=self._open_api_key_settings,
        )
        self.set_key_button.grid(row=0, column=0, padx=12, pady=8, sticky="w")

        self.tabview = ctk.CTkTabview(self, corner_radius=0)
        self.tabview.grid(row=1, column=0, sticky="nsew", padx=0, pady=0)

        self.tabview.add("Annotate")
        self.tabview.add("Embed & Visualize")

        self._build_annotate_tab(self.tabview.tab("Annotate"))
        self._build_embed_tab(self.tabview.tab("Embed & Visualize"))

    def _build_annotate_tab(self, parent: ctk.CTkFrame) -> None:
        parent.columnconfigure(0, weight=1)
        parent.rowconfigure(0, weight=1)

        scroll = ctk.CTkScrollableFrame(parent, corner_radius=0)
        scroll.grid(row=0, column=0, sticky="nsew", padx=0, pady=0)
        scroll.columnconfigure(0, weight=1)

        header = ctk.CTkFrame(scroll, fg_color="transparent")
        header.grid(row=0, column=0, sticky="ew", padx=20, pady=(18, 6))
        header.columnconfigure(0, weight=1)
        ctk.CTkLabel(
            header, text="Annotate", font=ctk.CTkFont(size=22, weight="bold")
        ).grid(row=0, column=0, sticky="w")
        ctk.CTkLabel(
            header,
            textvariable=self.status_var,
            font=ctk.CTkFont(size=12),
            text_color=("gray50", "gray70"),
        ).grid(row=1, column=0, sticky="w", pady=(2, 0))

        self._build_inputs(scroll)
        self._build_prompt(scroll)
        self._build_table(scroll)
        self._build_log(scroll)

    def _build_embed_tab(self, parent: ctk.CTkFrame) -> None:
        parent.columnconfigure(0, weight=1)
        parent.rowconfigure(0, weight=1)

        scroll = ctk.CTkScrollableFrame(parent, corner_radius=0)
        scroll.grid(row=0, column=0, sticky="nsew")
        scroll.columnconfigure(0, weight=1)

        # ── Header ───────────────────────────────────────────────────────────
        header = ctk.CTkFrame(scroll, fg_color="transparent")
        header.grid(row=0, column=0, sticky="ew", padx=20, pady=(18, 6))
        header.columnconfigure(0, weight=1)
        ctk.CTkLabel(
            header, text="Embed & Visualize", font=ctk.CTkFont(size=22, weight="bold")
        ).grid(row=0, column=0, sticky="w")
        ctk.CTkLabel(
            header,
            textvariable=self.embed_status_var,
            font=ctk.CTkFont(size=12),
            text_color=("gray50", "gray70"),
        ).grid(row=1, column=0, sticky="w", pady=(2, 0))

        # ── Inputs panel ─────────────────────────────────────────────────────
        inputs = ctk.CTkFrame(scroll, corner_radius=10)
        inputs.grid(row=1, column=0, sticky="ew", padx=20, pady=(0, 10))
        inputs.columnconfigure(1, weight=1)
        pad = {"padx": 12, "pady": 6}

        ctk.CTkLabel(inputs, text="Data folder", font=ctk.CTkFont(size=13)).grid(
            row=0, column=0, sticky="w", **pad
        )
        ctk.CTkEntry(inputs, textvariable=self.embed_folder_var, height=32).grid(
            row=0, column=1, sticky="ew", pady=6, padx=(0, 6)
        )
        ctk.CTkButton(inputs, text="Browse", width=90,
                      command=self._embed_browse_folder).grid(
            row=0, column=2, padx=(0, 12), pady=6
        )

        ctk.CTkLabel(inputs, text="Labels CSV", font=ctk.CTkFont(size=13)).grid(
            row=1, column=0, sticky="w", **pad
        )
        ctk.CTkEntry(inputs, textvariable=self.embed_labels_csv_var, height=32).grid(
            row=1, column=1, sticky="ew", pady=6, padx=(0, 6)
        )
        csv_btns = ctk.CTkFrame(inputs, fg_color="transparent")
        csv_btns.grid(row=1, column=2, padx=(0, 12), pady=6)
        ctk.CTkButton(csv_btns, text="Browse", width=60,
                      command=self._embed_browse_csv).grid(row=0, column=0, padx=(0, 4))
        ctk.CTkButton(
            csv_btns, text="Clear", width=50,
            fg_color="gray50", hover_color="gray40",
            command=lambda: self.embed_labels_csv_var.set(""),
        ).grid(row=0, column=1)

        ctk.CTkLabel(inputs, text="Output JSONL", font=ctk.CTkFont(size=13)).grid(
            row=2, column=0, sticky="w", **pad
        )
        ctk.CTkEntry(inputs, textvariable=self.embed_output_var, height=32).grid(
            row=2, column=1, sticky="ew", pady=6, padx=(0, 6)
        )
        ctk.CTkButton(inputs, text="Browse", width=90,
                      command=self._embed_browse_output).grid(
            row=2, column=2, padx=(0, 12), pady=6
        )

        ctk.CTkLabel(inputs, text="Media", font=ctk.CTkFont(size=13)).grid(
            row=3, column=0, sticky="w", **pad
        )
        opts = ctk.CTkFrame(inputs, fg_color="transparent")
        opts.grid(row=3, column=1, columnspan=2, sticky="w", pady=6, padx=(0, 12))
        ctk.CTkRadioButton(opts, text="Audio",
                           variable=self.embed_media_type_var, value="audio").grid(
            row=0, column=0, padx=(0, 16)
        )
        ctk.CTkRadioButton(opts, text="Image",
                           variable=self.embed_media_type_var, value="image").grid(
            row=0, column=1, padx=(0, 20)
        )
        ctk.CTkCheckBox(opts, text="Recursive", variable=self.embed_recursive_var).grid(
            row=0, column=2, padx=(0, 16)
        )

        # ── Action row ───────────────────────────────────────────────────────
        actions = ctk.CTkFrame(inputs, fg_color="transparent")
        actions.grid(row=4, column=1, columnspan=2, sticky="ew",
                     pady=(6, 14), padx=(0, 12))
        actions.columnconfigure(2, weight=1)

        self.embed_start_btn = ctk.CTkButton(
            actions, text="Start / Resume", width=140,
            fg_color=("#2563eb", "#1d4ed8"), hover_color=("#1d4ed8", "#1e40af"),
            command=self._embed_start,
        )
        self.embed_start_btn.grid(row=0, column=0, padx=(0, 8))

        self.embed_stop_btn = ctk.CTkButton(
            actions, text="Stop After Current", width=140,
            fg_color=("gray60", "gray40"), hover_color=("gray50", "gray30"),
            state="disabled", command=self._embed_stop,
        )
        self.embed_stop_btn.grid(row=0, column=1, padx=(0, 16))

        self.embed_progress_bar = ctk.CTkProgressBar(actions, height=14)
        self.embed_progress_bar.grid(row=0, column=2, sticky="ew")
        self.embed_progress_bar.set(0)

        # ── Visualize panel ──────────────────────────────────────────────────
        viz_panel = ctk.CTkFrame(scroll, corner_radius=10)
        viz_panel.grid(row=2, column=0, sticky="ew", padx=20, pady=(0, 10))
        viz_panel.columnconfigure(0, weight=1)

        viz_header = ctk.CTkFrame(viz_panel, fg_color="transparent")
        viz_header.grid(row=0, column=0, sticky="ew", padx=12, pady=(10, 4))
        viz_header.columnconfigure(0, weight=1)
        ctk.CTkLabel(
            viz_header, text="2-D UMAP Projection",
            font=ctk.CTkFont(size=13, weight="bold"),
        ).grid(row=0, column=0, sticky="w")
        self.visualize_btn = ctk.CTkButton(
            viz_header, text="Visualize", width=100,
            command=self._embed_visualize,
        )
        self.visualize_btn.grid(row=0, column=1, sticky="e")

        # Placeholder frame where the matplotlib canvas will be embedded
        self.embed_plot_frame = ctk.CTkFrame(viz_panel, fg_color="transparent", height=480)
        self.embed_plot_frame.grid(row=1, column=0, sticky="nsew", padx=12, pady=(0, 12))
        self.embed_plot_frame.columnconfigure(0, weight=1)
        self.embed_plot_frame.rowconfigure(0, weight=0)  # navigation toolbar
        self.embed_plot_frame.rowconfigure(1, weight=1)  # canvas
        self.embed_plot_frame.grid_propagate(False)

        # ── Log panel ────────────────────────────────────────────────────────
        log_panel = ctk.CTkFrame(scroll, corner_radius=10)
        log_panel.grid(row=3, column=0, sticky="ew", padx=20, pady=(0, 20))
        log_panel.columnconfigure(0, weight=1)
        ctk.CTkLabel(
            log_panel, text="Log", font=ctk.CTkFont(size=13, weight="bold")
        ).grid(row=0, column=0, sticky="w", padx=12, pady=(10, 4))
        self.embed_log_text = ctk.CTkTextbox(log_panel, height=120, corner_radius=6,
                                              state="disabled")
        self.embed_log_text.grid(row=1, column=0, sticky="ew", padx=12, pady=(0, 12))

    # ── Embed tab helpers ────────────────────────────────────────────────────

    def _embed_browse_folder(self) -> None:
        folder = filedialog.askdirectory(title="Choose data folder for embedding")
        if folder:
            self.embed_folder_var.set(folder)
            self._embed_set_default_output(Path(folder))
            self._embed_auto_detect_labels(Path(folder))
            self._embed_try_load_existing()

    def _embed_browse_csv(self) -> None:
        path = filedialog.askopenfilename(
            title="Choose labels CSV",
            filetypes=[("CSV files", "*.csv"), ("All files", "*.*")],
        )
        if path:
            self.embed_labels_csv_var.set(path)

    def _embed_browse_output(self) -> None:
        path = filedialog.asksaveasfilename(
            title="Choose embeddings JSONL output",
            defaultextension=".jsonl",
            filetypes=[("JSONL files", "*.jsonl"), ("All files", "*.*")],
        )
        if path:
            self.embed_output_var.set(path)

    def _embed_set_default_output(self, folder: Path) -> None:
        if not self.embed_output_var.get().strip():
            slug = re.sub(r"[^A-Za-z0-9_.-]+", "_", folder.name).strip("_") or "run"
            self.embed_output_var.set(str(Path.cwd() / "runs" / f"{slug}_embeddings.jsonl"))

    def _embed_auto_detect_labels(self, folder: Path) -> None:
        """Auto-populate labels CSV if a .csv file exists in or beside the folder."""
        if self.embed_labels_csv_var.get().strip():
            return
        # Look for a CSV in the folder or its parent with common names
        candidates = [
            folder / "labels.csv",
            folder / "metadata.csv",
            folder.parent / f"{folder.name}.csv",
            folder.parent / "labels.csv",
        ]
        for candidate in candidates:
            if candidate.exists() and candidate.is_file():
                self.embed_labels_csv_var.set(str(candidate))
                return
        # Fallback: any single CSV in the folder
        csvs = [p for p in folder.iterdir() if p.suffix.lower() == ".csv"]
        if len(csvs) == 1:
            self.embed_labels_csv_var.set(str(csvs[0]))

    def _embed_try_load_existing(self) -> None:
        """If embeddings already exist for the selected folder, show the UMAP plot."""
        output_str = self.embed_output_var.get().strip()
        if not output_str:
            return
        output_file = Path(output_str).expanduser().resolve()
        if not output_file.exists():
            return
        try:
            records = load_embeddings_jsonl(output_file)
            if len(records) >= 4:
                count = len(records)
                self.embed_status_var.set(
                    f"Found {count} existing embeddings. Showing projection…"
                )
                self.after(100, self._embed_visualize)
            elif records:
                self.embed_status_var.set(
                    f"Found {len(records)} embedding(s). Need ≥4 to visualize."
                )
        except Exception:
            pass

    def _embed_append_log(self, message: str) -> None:
        self.embed_log_text.configure(state="normal")
        current = self.embed_log_text.get("1.0", "end").strip()
        next_text = f"{current}\n{message}".strip() if current else message
        self.embed_log_text.delete("1.0", "end")
        self.embed_log_text.insert("1.0", next_text)
        self.embed_log_text.see("end")
        self.embed_log_text.configure(state="disabled")

    def _embed_start(self) -> None:
        if self.embed_worker_thread and self.embed_worker_thread.is_alive():
            return
        if not self._require_api_key():
            return

        folder_str = self.embed_folder_var.get().strip()
        output_str = self.embed_output_var.get().strip()
        if not folder_str:
            messagebox.showerror("Cannot start", "Choose a data folder first.")
            return
        folder = Path(folder_str).expanduser().resolve()
        if not folder.is_dir():
            messagebox.showerror("Cannot start", f"Folder not found: {folder}")
            return
        if not output_str:
            self._embed_set_default_output(folder)
            output_str = self.embed_output_var.get().strip()
        output_file = Path(output_str).expanduser().resolve()

        labels_str = self.embed_labels_csv_var.get().strip()
        labels_csv = Path(labels_str).expanduser().resolve() if labels_str else None

        media_type = self.embed_media_type_var.get()
        recursive = self.embed_recursive_var.get()

        self.embed_stop_event.clear()
        self.embed_start_btn.configure(state="disabled")
        self.embed_stop_btn.configure(state="normal")
        self.embed_progress_bar.set(0)
        self.embed_status_var.set("Starting embedding run…")
        self._embed_append_log("Starting embedding run.")

        self.embed_worker_thread = threading.Thread(
            target=self._embed_worker,
            args=(folder, media_type, recursive, labels_csv, output_file),
            daemon=True,
        )
        self.embed_worker_thread.start()

    def _embed_stop(self) -> None:
        self.embed_stop_event.set()
        self.embed_status_var.set("Stop requested. Finishing current file…")

    def _embed_worker(
        self,
        folder: Path,
        media_type: str,
        recursive: bool,
        labels_csv: Path | None,
        output_file: Path,
    ) -> None:
        try:
            files = discover_files(folder, media_type, recursive)
            if not files:
                self.embed_event_queue.put(("done", f"No {media_type} files found in {folder}."))
                return

            # Load labels if a CSV is provided (optional, best-effort: unmatched
            # rows are ignored and unmatched files stay unlabeled).
            labels: dict[str, str] = {}
            if labels_csv:
                keys = {file_key(p, folder, recursive) for p in files}
                labels = load_labels_lenient(labels_csv, keys)
                if len(labels) < len(keys):
                    self.embed_event_queue.put((
                        "log",
                        f"Labels CSV matched {len(labels)}/{len(keys)} file(s); "
                        "unmatched files will be unlabeled.",
                    ))

            already_done = load_embeddings_jsonl(output_file)
            pending = [p for p in files if file_key(p, folder, recursive) not in already_done]
            total = len(files)

            self.embed_event_queue.put((
                "status",
                f"{total} file(s) found. {len(already_done)} already embedded. "
                f"{len(pending)} remaining.",
            ))

            if not pending:
                self.embed_event_queue.put(("done", "Nothing to embed — all files already done."))
                return

            client = make_embed_client()

            for idx, path in enumerate(pending, start=1):
                if self.embed_stop_event.is_set():
                    self.embed_event_queue.put(("done", "Stopped."))
                    return

                key = file_key(path, folder, recursive)
                self.embed_event_queue.put(("status", f"[{idx}/{len(pending)}] {key}"))

                try:
                    vector = embed_file(client, path)
                except EmbedSkipped as exc:
                    self.embed_event_queue.put(("log", f"Skipped {key}: {exc}"))
                    self.embed_event_queue.put(("progress", (idx / len(pending)) * 100))
                    continue
                except RateLimitReached as exc:
                    self.embed_event_queue.put(("log", f"Rate limit: {exc}"))
                    self.embed_event_queue.put(("done", "Rate limit reached. State saved; re-run to resume."))
                    return

                record = {
                    "filename": key,
                    "label": labels.get(key),
                    "embedding": vector,
                }
                append_embedding_jsonl(output_file, record)
                self.embed_event_queue.put(("progress", (idx / len(pending)) * 100))

            self.embed_event_queue.put(("done", f"Done. Embeddings saved to {output_file}"))
        except Exception as exc:
            self.embed_event_queue.put(("error", str(exc)))

    def _embed_visualize(self) -> None:
        output_str = self.embed_output_var.get().strip()
        if not output_str:
            messagebox.showerror("Visualize", "No output JSONL file selected.")
            return
        output_file = Path(output_str).expanduser().resolve()
        if not output_file.exists():
            messagebox.showerror("Visualize", f"File not found: {output_file}")
            return

        self.embed_status_var.set("Running UMAP projection…")
        self.visualize_btn.configure(state="disabled")
        self.update_idletasks()

        threading.Thread(
            target=self._embed_visualize_worker,
            args=(output_file,),
            daemon=True,
        ).start()

    def _embed_visualize_worker(self, output_file: Path) -> None:
        """Run UMAP in background thread and post result to event queue."""
        try:
            records = list(load_embeddings_jsonl(output_file).values())
            if len(records) < 4:
                self.embed_event_queue.put(("log", "Need at least 4 embedded files to run UMAP."))
                self.embed_event_queue.put(("viz_done", None))
                return

            cache = umap_cache_path(output_file)
            fig = visualize_embeddings(records, cache_path=cache)
            self.embed_event_queue.put(("viz_done", fig))
        except Exception as exc:
            self.embed_event_queue.put(("log", f"Visualization failed: {exc}"))
            self.embed_event_queue.put(("viz_done", None))

    def _embed_poll_events(self) -> None:
        try:
            while True:
                kind, payload = self.embed_event_queue.get_nowait()
                if kind == "status":
                    self.embed_status_var.set(str(payload))
                    self._embed_append_log(str(payload))
                elif kind == "log":
                    self._embed_append_log(str(payload))
                elif kind == "progress":
                    self.embed_progress_bar.set(float(payload) / 100.0)
                elif kind == "viz_done":
                    self._embed_show_figure(payload)
                elif kind == "done":
                    self.embed_status_var.set(str(payload))
                    self._embed_append_log(str(payload))
                    self._embed_finish_worker()
                elif kind == "error":
                    self.embed_status_var.set("Run failed.")
                    self._embed_append_log(str(payload))
                    messagebox.showerror("Embedding failed", str(payload))
                    self._embed_finish_worker()
        except queue.Empty:
            pass
        self.after(100, self._embed_poll_events)

    def _embed_show_figure(self, fig: Any) -> None:
        """Display an interactive matplotlib figure in the plot frame (main thread)."""
        self.visualize_btn.configure(state="normal")
        if fig is None:
            self.embed_status_var.set("Visualization could not be generated.")
            return
        try:
            from matplotlib.backends.backend_tkagg import (
                FigureCanvasTkAgg,
                NavigationToolbar2Tk,
            )

            # Clear any previous canvas/toolbar before drawing the new one.
            if self._embed_toolbar is not None:
                self._embed_toolbar.destroy()
                self._embed_toolbar = None
            if self._embed_canvas_widget is not None:
                self._embed_canvas_widget.get_tk_widget().destroy()
                self._embed_canvas_widget = None

            canvas = FigureCanvasTkAgg(fig, master=self.embed_plot_frame)
            toolbar = NavigationToolbar2Tk(canvas, self.embed_plot_frame, pack_toolbar=False)
            toolbar.update()
            toolbar.grid(row=0, column=0, sticky="ew")
            canvas.get_tk_widget().grid(row=1, column=0, sticky="nsew")
            canvas.draw()
            self._embed_canvas_widget = canvas
            self._embed_toolbar = toolbar

            self._wire_plot_hover(fig, canvas, toolbar)
            self.embed_status_var.set(
                "UMAP ready — toolbar zooms/pans, hover a point for its file name."
            )
        except Exception as exc:  # noqa: BLE001 - surface plot errors in the status line.
            self.embed_status_var.set(f"Plot display error: {exc}")

    def _wire_plot_hover(self, fig: Any, canvas: Any, toolbar: Any) -> None:
        """Show the file name of the nearest scatter point under the cursor."""
        hover_artists = getattr(fig, "_hover_artists", None)
        if not hover_artists or not fig.axes:
            return
        ax = fig.axes[0]
        annotation = ax.annotate(
            "",
            xy=(0, 0),
            xytext=(12, 12),
            textcoords="offset points",
            bbox={"boxstyle": "round", "fc": "#ffffe0", "ec": "gray", "alpha": 0.95},
            fontsize=9,
            zorder=20,
        )
        annotation.set_visible(False)

        def hide() -> None:
            if annotation.get_visible():
                annotation.set_visible(False)
                canvas.draw_idle()

        def on_move(event: Any) -> None:
            # Don't fight the toolbar while panning/zooming.
            if toolbar.mode or event.inaxes is not ax:
                hide()
                return
            for artist, names in hover_artists:
                hit, info = artist.contains(event)
                if hit:
                    idx = info["ind"][0]
                    annotation.xy = artist.get_offsets()[idx]
                    annotation.set_text(names[idx])
                    annotation.set_visible(True)
                    canvas.draw_idle()
                    return
            hide()

        canvas.mpl_connect("motion_notify_event", on_move)

    def _embed_finish_worker(self) -> None:
        self.embed_start_btn.configure(state="normal")
        self.embed_stop_btn.configure(state="disabled")
        # Auto-visualize if there's an output file with enough records
        output_str = self.embed_output_var.get().strip()
        if output_str:
            output_file = Path(output_str).expanduser().resolve()
            if output_file.exists():
                self.after(200, self._embed_visualize)

    def _build_inputs(self, parent: ctk.CTkFrame) -> None:
        panel = ctk.CTkFrame(parent, corner_radius=10)
        panel.grid(row=1, column=0, sticky="ew", padx=20, pady=(0, 10))
        panel.columnconfigure(1, weight=1)

        pad = {"padx": 12, "pady": 6}

        # Data folder
        ctk.CTkLabel(panel, text="Data folder", font=ctk.CTkFont(size=13)).grid(
            row=0, column=0, sticky="w", **pad
        )
        ctk.CTkEntry(panel, textvariable=self.input_folder_var, height=32).grid(
            row=0, column=1, sticky="ew", pady=6, padx=(0, 6)
        )
        ctk.CTkButton(panel, text="Browse", width=90, command=self._browse_folder).grid(
            row=0, column=2, padx=(0, 12), pady=6
        )

        # Labels CSV
        ctk.CTkLabel(panel, text="Labels CSV", font=ctk.CTkFont(size=13)).grid(
            row=1, column=0, sticky="w", **pad
        )
        ctk.CTkEntry(panel, textvariable=self.labels_csv_var, height=32).grid(
            row=1, column=1, sticky="ew", pady=6, padx=(0, 6)
        )
        csv_btns = ctk.CTkFrame(panel, fg_color="transparent")
        csv_btns.grid(row=1, column=2, padx=(0, 12), pady=6)
        ctk.CTkButton(csv_btns, text="Browse", width=60, command=self._browse_csv).grid(
            row=0, column=0, padx=(0, 4)
        )
        ctk.CTkButton(
            csv_btns,
            text="Clear",
            width=50,
            fg_color="gray50",
            hover_color="gray40",
            command=lambda: self.labels_csv_var.set(""),
        ).grid(row=0, column=1)

        # Media options row
        ctk.CTkLabel(panel, text="Media", font=ctk.CTkFont(size=13)).grid(
            row=2, column=0, sticky="w", **pad
        )
        options_row = ctk.CTkFrame(panel, fg_color="transparent")
        options_row.grid(row=2, column=1, columnspan=2, sticky="w", pady=6, padx=(0, 12))
        ctk.CTkRadioButton(
            options_row, text="Audio", variable=self.media_type_var, value="audio"
        ).grid(row=0, column=0, padx=(0, 16))
        ctk.CTkRadioButton(
            options_row, text="Image", variable=self.media_type_var, value="image"
        ).grid(row=0, column=1, padx=(0, 20))
        ctk.CTkCheckBox(options_row, text="Recursive", variable=self.recursive_var).grid(
            row=0, column=2, padx=(0, 16)
        )
        ctk.CTkCheckBox(options_row, text="Rewrite prompt", variable=self.rewrite_var).grid(
            row=0, column=3, padx=(0, 20)
        )
        ctk.CTkLabel(options_row, text="Daily limit:", font=ctk.CTkFont(size=12)).grid(
            row=0, column=4, padx=(0, 4)
        )
        ctk.CTkEntry(options_row, textvariable=self.daily_limit_var, width=70, height=28).grid(
            row=0, column=5
        )

        # Output file
        ctk.CTkLabel(panel, text="Output file", font=ctk.CTkFont(size=13)).grid(
            row=3, column=0, sticky="w", **pad
        )
        ctk.CTkEntry(panel, textvariable=self.output_file_var, height=32).grid(
            row=3, column=1, sticky="ew", pady=6, padx=(0, 6)
        )
        ctk.CTkButton(panel, text="Browse", width=90, command=self._browse_output).grid(
            row=3, column=2, padx=(0, 12), pady=6
        )

        # State file
        ctk.CTkLabel(panel, text="State file", font=ctk.CTkFont(size=13)).grid(
            row=4, column=0, sticky="w", **pad
        )
        ctk.CTkEntry(panel, textvariable=self.state_file_var, height=32).grid(
            row=4, column=1, sticky="ew", pady=6, padx=(0, 6)
        )
        ctk.CTkButton(panel, text="Browse", width=90, command=self._browse_state).grid(
            row=4, column=2, padx=(0, 12), pady=6
        )

        # Instruction
        ctk.CTkLabel(panel, text="Instruction", font=ctk.CTkFont(size=13)).grid(
            row=5, column=0, sticky="nw", padx=12, pady=(10, 6)
        )
        self.instruction_text = ctk.CTkTextbox(panel, height=90, corner_radius=6)
        self.instruction_text.grid(
            row=5, column=1, columnspan=2, sticky="ew", pady=(10, 6), padx=(0, 12)
        )

        # Action buttons
        actions = ctk.CTkFrame(panel, fg_color="transparent")
        actions.grid(row=6, column=1, columnspan=2, sticky="ew", pady=(6, 14), padx=(0, 12))
        actions.columnconfigure(3, weight=1)

        self.preview_button = ctk.CTkButton(
            actions, text="Preview Files", width=120, command=self.preview
        )
        self.preview_button.grid(row=0, column=0, padx=(0, 8))
        self.start_button = ctk.CTkButton(
            actions,
            text="Start / Resume",
            width=140,
            fg_color=("#2563eb", "#1d4ed8"),
            hover_color=("#1d4ed8", "#1e40af"),
            command=self.start,
        )
        self.start_button.grid(row=0, column=1, padx=(0, 8))
        self.stop_button = ctk.CTkButton(
            actions,
            text="Stop After Current",
            width=140,
            fg_color=("gray60", "gray40"),
            hover_color=("gray50", "gray30"),
            state="disabled",
            command=self.stop,
        )
        self.stop_button.grid(row=0, column=2, padx=(0, 16))
        self.progress_bar = ctk.CTkProgressBar(actions, height=14)
        self.progress_bar.grid(row=0, column=3, sticky="ew")
        self.progress_bar.set(0)

    def _build_prompt(self, parent: ctk.CTkFrame) -> None:
        panel = ctk.CTkFrame(parent, corner_radius=10)
        panel.grid(row=2, column=0, sticky="ew", padx=20, pady=(0, 10))
        panel.columnconfigure(0, weight=1)
        ctk.CTkLabel(
            panel, text="Rewritten Prompt", font=ctk.CTkFont(size=13, weight="bold")
        ).grid(row=0, column=0, sticky="w", padx=12, pady=(10, 4))
        self.rewritten_text = ctk.CTkTextbox(panel, height=100, corner_radius=6, state="disabled")
        self.rewritten_text.grid(row=1, column=0, sticky="ew", padx=12, pady=(0, 12))

    def _build_table(self, parent: ctk.CTkFrame) -> None:
        panel = ctk.CTkFrame(parent, corner_radius=10)
        panel.grid(row=3, column=0, sticky="nsew", padx=20, pady=(0, 10))
        panel.columnconfigure(0, weight=1)
        panel.rowconfigure(1, weight=1)

        ctk.CTkLabel(
            panel, text="Results", font=ctk.CTkFont(size=13, weight="bold")
        ).grid(row=0, column=0, sticky="w", padx=12, pady=(10, 4))

        tree_frame = ctk.CTkFrame(panel, fg_color="transparent")
        tree_frame.grid(row=1, column=0, sticky="nsew", padx=12, pady=(0, 12))
        tree_frame.columnconfigure(0, weight=1)
        tree_frame.rowconfigure(0, weight=1)

        columns = (
            "status",
            "filename",
            "label",
            "annotation",
            "label_status",
            "corrected_label",
            "confidence",
            "notes",
            "parse_error",
        )
        self.tree = ttk.Treeview(
            tree_frame, columns=columns, show="headings", selectmode="browse", height=12
        )
        headings = {
            "status": "Status",
            "filename": "File",
            "label": "Label",
            "annotation": "Annotation",
            "label_status": "Label Status",
            "corrected_label": "Corrected Label",
            "confidence": "Confidence",
            "notes": "Notes",
            "parse_error": "Parse Error",
        }
        widths = {
            "status": 62,
            "filename": 200,
            "label": 270,
            "annotation": 140,
            "label_status": 72,
            "corrected_label": 270,
            "confidence": 58,
            "notes": 320,
            "parse_error": 130,
        }
        centered = {"status", "label_status", "confidence"}
        for column in columns:
            anchor = "center" if column in centered else "w"
            self.tree.heading(column, text=headings[column], anchor=anchor)
            self.tree.column(
                column, width=widths[column], minwidth=60, stretch=True, anchor=anchor
            )

        yscroll = ttk.Scrollbar(tree_frame, orient="vertical", command=self.tree.yview)
        xscroll = ttk.Scrollbar(tree_frame, orient="horizontal", command=self.tree.xview)
        self.tree.configure(yscrollcommand=yscroll.set, xscrollcommand=xscroll.set)
        self.tree.grid(row=0, column=0, sticky="nsew")
        yscroll.grid(row=0, column=1, sticky="ns")
        xscroll.grid(row=1, column=0, sticky="ew")
        self.tree.bind("<<TreeviewSelect>>", self._show_selected_details)
        # Keep wheel scrolling inside the table instead of bubbling up to the
        # surrounding CTkScrollableFrame (Windows/macOS use <MouseWheel>; Linux
        # uses <Button-4>/<Button-5>).
        for sequence in ("<MouseWheel>", "<Button-4>", "<Button-5>"):
            self.tree.bind(sequence, self._on_tree_scroll)

    def _build_log(self, parent: ctk.CTkFrame) -> None:
        panel = ctk.CTkFrame(parent, corner_radius=10)
        panel.grid(row=4, column=0, sticky="ew", padx=20, pady=(0, 20))
        panel.columnconfigure(0, weight=1)
        ctk.CTkLabel(
            panel, text="Selected Result / Log", font=ctk.CTkFont(size=13, weight="bold")
        ).grid(row=0, column=0, sticky="w", padx=12, pady=(10, 4))
        self.detail_text = ctk.CTkTextbox(panel, height=140, corner_radius=6, state="disabled")
        self.detail_text.grid(row=1, column=0, sticky="ew", padx=12, pady=(0, 12))

    def _browse_folder(self) -> None:
        folder = filedialog.askdirectory(title="Choose data folder")
        if folder:
            self.input_folder_var.set(folder)
            self._set_default_run_paths(Path(folder))

    def _browse_csv(self) -> None:
        path = filedialog.askopenfilename(
            title="Choose labels CSV",
            filetypes=[("CSV files", "*.csv"), ("All files", "*.*")],
        )
        if path:
            self.labels_csv_var.set(path)

    def _browse_output(self) -> None:
        path = filedialog.asksaveasfilename(
            title="Choose output JSONL file",
            defaultextension=".jsonl",
            filetypes=[("JSONL files", "*.jsonl"), ("All files", "*.*")],
        )
        if path:
            self.output_file_var.set(path)

    def _browse_state(self) -> None:
        path = filedialog.asksaveasfilename(
            title="Choose state JSON file",
            defaultextension=".json",
            filetypes=[("JSON files", "*.json"), ("All files", "*.*")],
        )
        if path:
            self.state_file_var.set(path)

    def _set_default_run_paths(self, folder: Path, *, load_from_state: bool = True) -> None:
        slug = re.sub(r"[^A-Za-z0-9_.-]+", "_", folder.name).strip("_") or "run"
        runs_dir = Path.cwd() / "runs"
        if not self.output_file_var.get().strip():
            self.output_file_var.set(str(runs_dir / f"{slug}_results.jsonl"))
        if not self.state_file_var.get().strip():
            self.state_file_var.set(str(runs_dir / f"{slug}_state.json"))
        if load_from_state:
            self._load_instruction_from_state()

    def _load_instruction_from_state(self) -> None:
        """Load settings from state file if it exists (previous run for this folder)."""
        state_path = self.state_file_var.get().strip()
        if not state_path:
            return
        path = Path(state_path).expanduser().resolve()
        if not path.exists():
            return
        try:
            state = load_state(path)
        except Exception:  # noqa: BLE001
            return

        # Only restore if state has actual run data
        if not state.get("raw_instruction"):
            return

        # Restore instruction
        if not self._instruction():
            self.instruction_text.delete("1.0", "end")
            self.instruction_text.insert("1.0", state["raw_instruction"])

        # Restore labels CSV
        labels_csv = state.get("labels_csv")
        if labels_csv and not self.labels_csv_var.get().strip():
            self.labels_csv_var.set(labels_csv)

        # Restore media type
        media_type = state.get("media_type")
        if media_type:
            self.media_type_var.set(media_type)

        # Auto-run preview
        self.after(100, self.preview)

    def _set_text(self, widget: ctk.CTkTextbox, value: str) -> None:
        widget.configure(state="normal")
        widget.delete("1.0", "end")
        widget.insert("1.0", value)
        widget.configure(state="disabled")

    def _append_log(self, message: str) -> None:
        self.detail_text.configure(state="normal")
        current = self.detail_text.get("1.0", "end").strip()
        next_text = f"{current}\n{message}".strip() if current else message
        self.detail_text.delete("1.0", "end")
        self.detail_text.insert("1.0", next_text)
        self.detail_text.see("end")
        self.detail_text.configure(state="disabled")

    def _instruction(self) -> str:
        return self.instruction_text.get("1.0", "end").strip()

    def _paths(self, *, require_instruction: bool) -> dict[str, Any]:
        input_folder = Path(self.input_folder_var.get().strip()).expanduser()
        if not self.output_file_var.get().strip():
            self._set_default_run_paths(input_folder, load_from_state=False)
        labels_text = self.labels_csv_var.get().strip()
        instruction = self._instruction()

        if require_instruction and not instruction:
            raise ConfigError("Write an instruction before starting.")

        daily_limit = self._parse_positive_int(self.daily_limit_var.get(), "Daily limit")
        rewrite_daily_limit = self._parse_nonnegative_int(
            self.rewrite_daily_limit_var.get(), "Rewrite daily limit"
        )

        return {
            "input_folder": input_folder.resolve(),
            "media_type": self.media_type_var.get(),
            "labels_csv": Path(labels_text).expanduser().resolve() if labels_text else None,
            "instruction": instruction,
            "output_file": Path(self.output_file_var.get().strip()).expanduser().resolve(),
            "state_file": Path(self.state_file_var.get().strip()).expanduser().resolve(),
            "daily_limit": daily_limit,
            "rewrite_daily_limit": rewrite_daily_limit,
            "recursive": self.recursive_var.get(),
            "rewrite": self.rewrite_var.get(),
        }

    def _parse_positive_int(self, value: str, name: str) -> int:
        try:
            parsed = int(value)
        except ValueError as exc:
            raise ConfigError(f"{name} must be a number.") from exc
        if parsed < 1:
            raise ConfigError(f"{name} must be at least 1.")
        return parsed

    def _parse_nonnegative_int(self, value: str, name: str) -> int:
        try:
            parsed = int(value)
        except ValueError as exc:
            raise ConfigError(f"{name} must be a number.") from exc
        if parsed < 0:
            raise ConfigError(f"{name} cannot be negative.")
        return parsed

    def _load_items(self, paths: dict[str, Any]) -> list[MediaItem]:
        media_paths = discover_media(
            paths["input_folder"], paths["media_type"], paths["recursive"]
        )
        if not media_paths:
            raise ConfigError(
                f"No {paths['media_type']} files found in {paths['input_folder']}."
            )
        keyed = [
            (path, item_key(path, paths["input_folder"], paths["recursive"]))
            for path in media_paths
        ]
        labels = load_labels(paths["labels_csv"], {key for _, key in keyed})
        return [
            MediaItem(path=path, key=key, label=labels.get(key))
            for path, key in keyed
        ]

    def _load_results(self, output_file: Path) -> dict[str, dict[str, Any]]:
        return load_jsonl_by_filename(output_file)

    def preview(self) -> None:
        try:
            paths = self._paths(require_instruction=False)
            items = self._load_items(paths)
            state = load_state(paths["state_file"])
            results = self._load_results(paths["output_file"])
            self._populate_table(items, state, results)
            rewritten = state.get("rewritten_instruction", "")
            self._set_text(self.rewritten_text, str(rewritten) if rewritten else "")
            processed_count = len(state.get("processed", {}))
            self.status_var.set(
                f"Found {len(items)} file(s). Already processed: {processed_count}."
            )
        except Exception as exc:  # noqa: BLE001 - show UI errors compactly.
            messagebox.showerror("Preview failed", str(exc))

    def _populate_table(
        self,
        items: list[MediaItem],
        state: dict[str, Any],
        results: dict[str, dict[str, Any]],
    ) -> None:
        self.tree.delete(*self.tree.get_children())
        self.row_payloads.clear()
        processed = state.get("processed", {})
        for item in items:
            row = results.get(item.key)
            response = (row or {}).get("response") or {}
            parse_error = (row or {}).get("parse_error")
            status = "Done" if item.key in processed else "Pending"
            values = (
                status,
                item.key,
                item.label or "",
                response.get("annotation", ""),
                response.get("label_status", ""),
                response.get("corrected_label", ""),
                response.get("confidence", ""),
                response.get("notes", ""),
                parse_error or "",
            )
            self.tree.insert("", "end", iid=item.key, values=values)
            self.row_payloads[item.key] = row or {
                "filename": item.key,
                "label": item.label,
                "response": response,
                "parse_error": parse_error,
            }

    def _on_tree_scroll(self, event: tk.Event) -> str:
        """Scroll only the Results table, not the surrounding scrollable frame.

        CTkScrollableFrame binds the mouse wheel via ``bind_all`` (the "all"
        bindtag, dispatched last), so returning "break" here cancels that outer
        handler while the cursor is over the table.
        """
        if event.num == 4:        # Linux wheel up
            delta = -1
        elif event.num == 5:      # Linux wheel down
            delta = 1
        else:                     # Windows / macOS
            delta = -1 if event.delta > 0 else 1
        self.tree.yview_scroll(delta, "units")
        return "break"

    def _show_selected_details(self, _event: object | None = None) -> None:
        selected = self.tree.selection()
        if not selected:
            return
        payload = self.row_payloads.get(selected[0], {})
        self._set_text(
            self.detail_text,
            json.dumps(payload, ensure_ascii=False, indent=2),
        )

    def _set_row_status(self, key: str, status: str) -> None:
        if not self.tree.exists(key):
            return
        values = list(self.tree.item(key, "values"))
        values[0] = status
        self.tree.item(key, values=values)
        self.tree.see(key)

    def _set_row_result(self, key: str, result: dict[str, Any]) -> None:
        if not self.tree.exists(key):
            return
        response = result.get("response") or {}
        values = list(self.tree.item(key, "values"))
        values[0] = "Done" if not result.get("parse_error") else "Parse issue"
        values[3] = response.get("annotation", "")
        values[4] = response.get("label_status", "")
        values[5] = response.get("corrected_label", "")
        values[6] = response.get("confidence", "")
        values[7] = response.get("notes", "")
        values[8] = result.get("parse_error") or ""
        self.tree.item(key, values=values)
        self.row_payloads[key] = result
        self.tree.see(key)

    def start(self) -> None:
        if self.worker_thread and self.worker_thread.is_alive():
            return
        if not self._require_api_key():
            return
        try:
            paths = self._paths(require_instruction=True)
            items = self._load_items(paths)
            state = load_state(paths["state_file"])
            results = self._load_results(paths["output_file"])
            self._populate_table(items, state, results)
        except Exception as exc:  # noqa: BLE001 - show UI errors compactly.
            messagebox.showerror("Cannot start", str(exc))
            return

        self.stop_event.clear()
        self.start_button.configure(state="disabled")
        self.preview_button.configure(state="disabled")
        self.stop_button.configure(state="normal")
        self.progress_bar.set(0)
        self.status_var.set("Starting run...")
        self._append_log("Starting run.")

        self.worker_thread = threading.Thread(
            target=self._worker,
            args=(paths, items),
            daemon=True,
        )
        self.worker_thread.start()

    def stop(self) -> None:
        self.stop_event.set()
        self.status_var.set("Stop requested. Waiting for the current file to finish.")

    def _worker(self, paths: dict[str, Any], items: list[MediaItem]) -> None:
        try:
            client = make_client()
            state = load_state(paths["state_file"])
            configure_state(
                state,
                input_folder=paths["input_folder"],
                media_type=paths["media_type"],
                raw_instruction=paths["instruction"],
                labels_csv=paths["labels_csv"],
                process_model=DEFAULT_PROCESS_MODEL,
                rewrite_model=DEFAULT_REWRITE_MODEL,
                state_path=paths["state_file"],
            )

            rewritten = self._ensure_rewritten_prompt(client, paths, state)
            state["rewritten_instruction"] = rewritten
            save_state(paths["state_file"], state)
            self.event_queue.put(("rewritten", rewritten))

            processed = state.setdefault("processed", {})
            pending = [item for item in items if item.key not in processed]
            date = today_key()
            daily_counts = state.setdefault("daily_counts", {})
            processed_today = int(daily_counts.get(date, 0))
            remaining_today = paths["daily_limit"] - processed_today
            if remaining_today <= 0:
                self.event_queue.put(
                    (
                        "done",
                        f"Daily limit already reached for {date}: "
                        f"{processed_today}/{paths['daily_limit']}.",
                    )
                )
                return

            run_pending = pending[:remaining_today]
            total = len(run_pending)
            if total == 0:
                self.event_queue.put(("done", "Nothing to process."))
                return

            self.event_queue.put(
                (
                    "status",
                    f"Processing {total} file(s). {len(pending) - total} will remain pending.",
                )
            )

            for index, item in enumerate(run_pending, start=1):
                if self.stop_event.is_set():
                    self.event_queue.put(("done", "Stopped before starting the next file."))
                    return

                self.event_queue.put(("row_status", (item.key, "Running")))
                self.event_queue.put(("status", f"[{index}/{total}] {item.key}"))
                try:
                    result = annotate_item(
                        client,
                        item=item,
                        media_type=paths["media_type"],
                        rewritten_instruction=rewritten,
                        process_model=DEFAULT_PROCESS_MODEL,
                        max_retries=3,
                        base_sleep_seconds=5.0,
                        keep_uploaded_files=False,
                    )
                except RateLimitReached as exc:
                    save_state(paths["state_file"], state)
                    self.event_queue.put(
                        (
                            "done",
                            "Gemini reported a quota/rate limit. State was saved.",
                        )
                    )
                    self.event_queue.put(("log", str(exc)))
                    return

                append_jsonl(paths["output_file"], result)
                processed[item.key] = {
                    "processed_at": result["processed_at"],
                    "output_file": str(paths["output_file"]),
                    "parse_error": result["parse_error"],
                }
                daily_counts[date] = int(daily_counts.get(date, 0)) + 1
                save_state(paths["state_file"], state)
                self.event_queue.put(("row_result", (item.key, result)))
                self.event_queue.put(("progress", (index / total) * 100))

            remaining = len(items) - len(processed)
            if remaining:
                self.event_queue.put(("done", f"Run complete for today. Remaining files: {remaining}."))
            else:
                self.event_queue.put(("done", "All files processed."))
        except Exception as exc:  # noqa: BLE001 - surface worker errors in the UI.
            self.event_queue.put(("error", str(exc)))

    def _ensure_rewritten_prompt(
        self,
        client: Any,
        paths: dict[str, Any],
        state: dict[str, Any],
    ) -> str:
        saved = state.get("rewritten_instruction")
        if saved:
            return str(saved)
        if not paths["rewrite"]:
            state["rewritten_instruction"] = paths["instruction"]
            state["rewrite_skipped"] = True
            return paths["instruction"]

        date = today_key()
        rewrite_counts = state.setdefault("rewrite_daily_counts", {})
        used_today = int(rewrite_counts.get(date, 0))
        if used_today >= paths["rewrite_daily_limit"]:
            raise ConfigError(
                f"Rewrite daily limit reached for {date}: "
                f"{used_today}/{paths['rewrite_daily_limit']}."
            )

        self.event_queue.put(("status", f"Rewriting prompt with {DEFAULT_REWRITE_MODEL}..."))
        try:
            rewritten = rewrite_instruction(
                client,
                raw_instruction=paths["instruction"],
                rewrite_model=DEFAULT_REWRITE_MODEL,
                max_retries=3,
                base_sleep_seconds=5.0,
            )
        except Exception as exc:  # noqa: BLE001 - fallback to lighter model.
            self.event_queue.put((
                "log",
                f"{DEFAULT_REWRITE_MODEL} failed: {exc}. "
                f"Falling back to {DEFAULT_PROCESS_MODEL}...",
            ))
            self.event_queue.put((
                "status",
                f"Falling back to {DEFAULT_PROCESS_MODEL} for rewrite...",
            ))
            rewritten = rewrite_instruction(
                client,
                raw_instruction=paths["instruction"],
                rewrite_model=DEFAULT_PROCESS_MODEL,
                max_retries=3,
                base_sleep_seconds=5.0,
            )
        rewrite_counts[date] = used_today + 1
        state["rewritten_instruction"] = rewritten
        state["rewrite_skipped"] = False
        return rewritten

    def _poll_events(self) -> None:
        try:
            while True:
                kind, payload = self.event_queue.get_nowait()
                if kind == "status":
                    self.status_var.set(str(payload))
                    self._append_log(str(payload))
                elif kind == "log":
                    self._append_log(str(payload))
                elif kind == "rewritten":
                    self._set_text(self.rewritten_text, str(payload))
                elif kind == "row_status":
                    key, status = payload
                    self._set_row_status(key, status)
                elif kind == "row_result":
                    key, result = payload
                    self._set_row_result(key, result)
                elif kind == "progress":
                    self.progress_bar.set(float(payload) / 100.0)
                elif kind == "done":
                    self.status_var.set(str(payload))
                    self._append_log(str(payload))
                    self._finish_worker()
                elif kind == "error":
                    self.status_var.set("Run failed.")
                    self._append_log(str(payload))
                    messagebox.showerror("Run failed", str(payload))
                    self._finish_worker()
        except queue.Empty:
            pass
        self.after(100, self._poll_events)

    def _finish_worker(self) -> None:
        self.start_button.configure(state="normal")
        self.preview_button.configure(state="normal")
        self.stop_button.configure(state="disabled")

    def _require_api_key(self, backend_id: str = DEFAULT_BACKEND) -> bool:
        """True if *backend_id* has a key; else show an error and return False."""
        if has_api_key(backend_id):
            return True
        messagebox.showerror(
            "API key required",
            f"No API key is set for {BACKENDS[backend_id].label}.\n\n"
            "Click 'Set API Key' in the top-left corner to add one.",
        )
        return False

    def _maybe_prompt_first_launch(self) -> None:
        """On first launch with no key configured, open the key dialog once."""
        if not has_api_key():
            self._open_api_key_settings()

    def _open_api_key_settings(self) -> None:
        """Open (or focus) the per-backend API-key manager."""
        if self._settings_win is not None and self._settings_win.winfo_exists():
            self._settings_win.lift()
            self._settings_win.focus()
            return

        win = ctk.CTkToplevel(self)
        self._settings_win = win
        win.title("API keys")
        win.transient(self)
        win.resizable(False, False)

        ctk.CTkLabel(
            win,
            text=(
                "Enter an API key for each backend you want to use.\n"
                "Keys are stored securely in your OS keyring."
            ),
            font=ctk.CTkFont(size=13),
            justify="left",
        ).pack(padx=18, pady=(18, 10), anchor="w")

        for backend in BACKENDS.values():
            self._build_backend_row(win, backend)

        ctk.CTkButton(win, text="Close", width=90, command=win.destroy).pack(
            padx=18, pady=(6, 16), anchor="e"
        )

        win.after(200, lambda: win.winfo_exists() and win.grab_set())

    def _build_backend_row(self, parent: ctk.CTkToplevel, backend) -> None:
        frame = ctk.CTkFrame(parent, corner_radius=8)
        frame.pack(padx=18, pady=6, fill="x")
        frame.columnconfigure(0, weight=1)

        ctk.CTkLabel(
            frame, text=backend.label, font=ctk.CTkFont(size=13, weight="bold")
        ).grid(row=0, column=0, columnspan=4, sticky="w", padx=12, pady=(10, 0))

        status = ctk.CTkLabel(
            frame, text="", font=ctk.CTkFont(size=11),
            text_color=("gray40", "gray60"),
        )
        status.grid(row=1, column=0, columnspan=4, sticky="w", padx=12, pady=(0, 6))

        entry = ctk.CTkEntry(
            frame, show="•", placeholder_text="Paste API key", width=300
        )
        entry.grid(row=2, column=0, sticky="ew", padx=12, pady=(0, 12))

        show_var = tk.BooleanVar(value=False)
        ctk.CTkCheckBox(
            frame, text="Show", width=60, variable=show_var,
            command=lambda: entry.configure(show="" if show_var.get() else "•"),
        ).grid(row=2, column=1, padx=(0, 8), pady=(0, 12))

        save_btn = ctk.CTkButton(frame, text="Save", width=70)
        save_btn.grid(row=2, column=2, padx=(0, 8), pady=(0, 12))
        save_fg = save_btn.cget("fg_color")
        save_hover = save_btn.cget("hover_color")
        clear_btn = ctk.CTkButton(
            frame, text="Clear", width=70,
            fg_color="gray50", hover_color="gray40",
        )
        clear_btn.grid(row=2, column=3, padx=(0, 12), pady=(0, 12))

        def refresh() -> None:
            source = key_source(backend.id)
            if source == "environment":
                status.configure(
                    text="Set via environment / .env (takes priority over a saved key)."
                )
                clear_btn.configure(state="disabled")
            elif source == "keyring":
                status.configure(text="Saved in your OS keyring.")
                clear_btn.configure(state="normal")
            else:
                status.configure(text="Not set.")
                clear_btn.configure(state="disabled")

        def save() -> None:
            key = entry.get().strip()
            if not key:
                return
            try:
                store_api_key(key, backend.id)
            except ConfigError as exc:
                messagebox.showerror("API key", str(exc), parent=self._settings_win)
                return
            entry.delete(0, "end")
            refresh()
            # Brief green "Saved ✓" confirmation, then revert.
            save_btn.configure(text="Saved ✓", fg_color="#16a34a", hover_color="#15803d")
            save_btn.after(
                1600,
                lambda: save_btn.winfo_exists()
                and save_btn.configure(text="Save", fg_color=save_fg, hover_color=save_hover),
            )

        def clear() -> None:
            clear_api_key(backend.id)
            refresh()

        save_btn.configure(command=save)
        clear_btn.configure(command=clear)
        entry.bind("<Return>", lambda _e: save())
        refresh()


def main() -> None:
    app = AnnotatorApp()
    app.mainloop()


if __name__ == "__main__":
    main()
