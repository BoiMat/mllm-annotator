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
    DEFAULT_OUTPUT_FIELDS,
    DEFAULT_PROCESS_MODEL,
    DEFAULT_REWRITE_MODEL,
    MediaItem,
    RateLimitReached,
    annotate_item,
    append_jsonl,
    configure_state,
    csv_columns,
    csv_sample_rows,
    default_spec,
    design_annotation_spec,
    discover_media,
    item_key,
    load_jsonl_by_filename,
    load_rows,
    load_state,
    make_client,
    save_state,
    today_key,
    validate_spec,
)
from .embedder import (
    EmbedSkipped,
    append_embedding_jsonl,
    discover_files,
    embed_file,
    file_key,
    load_embeddings_jsonl,
    load_rows_lenient,
    make_embed_client,
    umap_cache_path,
    visualize_embeddings,
)

ctk.set_appearance_mode("system")
ctk.set_default_color_theme("blue")


class AnnotatorApp(ctk.CTk):
    """Desktop GUI for the annotator, with two tabs.

    The **Annotate** tab drives a run in stages: pick inputs, let Gemini propose
    an annotation spec (rewritten instruction + output fields), optionally edit
    and approve it, then Start/Resume — which streams results into a dynamic
    table backed by the same JSONL files as the CLI. The **Embed & Visualize**
    tab embeds the media and shows an interactive 2-D UMAP projection, colorable
    by any CSV column. Long work runs on background threads that post events to
    per-tab queues drained by ``after``-scheduled pollers on the main thread.
    """

    def __init__(self) -> None:
        """Set up window state, build both tabs, and start the event pollers."""
        super().__init__()
        self.title("mLLM Annotator")
        self.geometry("1280x880")
        self.minsize(1000, 700)

        self.event_queue: queue.Queue[tuple[str, Any]] = queue.Queue()
        self.worker_thread: threading.Thread | None = None
        self.stop_event = threading.Event()
        self.row_payloads: dict[str, dict[str, Any]] = {}
        self.current_spec: dict[str, Any] | None = None
        self.tree_columns: tuple[str, ...] = ()
        self._spec_approved = False
        self._spec_collapsed = False
        self._paths_collapsed = True
        self._proposed_input_columns: list[dict[str, Any]] = []
        self._field_rows: list[dict[str, Any]] = []
        self.propose_thread: threading.Thread | None = None

        # ── Embed tab state ──────────────────────────────────────────────────
        self.embed_folder_var = tk.StringVar()
        self.embed_labels_csv_var = tk.StringVar()
        self.embed_media_type_var = tk.StringVar(value="audio")
        self.embed_recursive_var = tk.BooleanVar(value=False)
        self.embed_color_by_var = tk.StringVar(value="(none)")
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
        """Build the persistent top bar (API key) and the two-tab view."""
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
        """Assemble the Annotate tab: inputs, spec panel, results table, log."""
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
        self._build_spec(scroll)
        self._build_table(scroll)
        self._build_log(scroll)

    def _build_embed_tab(self, parent: ctk.CTkFrame) -> None:
        """Assemble the Embed & Visualize tab: inputs, UMAP plot panel, log."""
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
        ctk.CTkLabel(
            viz_header, text="Color by:", font=ctk.CTkFont(size=12),
        ).grid(row=0, column=1, sticky="e", padx=(0, 6))
        self.embed_color_menu = ctk.CTkOptionMenu(
            viz_header, width=150, values=["(none)"],
            variable=self.embed_color_by_var,
            command=self._embed_on_color_change,
        )
        self.embed_color_menu.grid(row=0, column=2, sticky="e", padx=(0, 8))
        self.visualize_btn = ctk.CTkButton(
            viz_header, text="Visualize", width=100,
            command=self._embed_visualize,
        )
        self.visualize_btn.grid(row=0, column=3, sticky="e")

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
        """Pick the data folder, set defaults, and show any existing plot."""
        folder = filedialog.askdirectory(title="Choose data folder for embedding")
        if folder:
            self.embed_folder_var.set(folder)
            self._embed_set_default_output(Path(folder))
            self._embed_auto_detect_labels(Path(folder))
            self._embed_try_load_existing()

    def _embed_browse_csv(self) -> None:
        """Pick a labels CSV and refresh the 'Color by' choices from its header."""
        path = filedialog.askopenfilename(
            title="Choose labels CSV",
            filetypes=[("CSV files", "*.csv"), ("All files", "*.*")],
        )
        if path:
            self.embed_labels_csv_var.set(path)
            self._embed_refresh_color_columns()

    def _embed_browse_output(self) -> None:
        """Pick the embeddings JSONL output path."""
        path = filedialog.asksaveasfilename(
            title="Choose embeddings JSONL output",
            defaultextension=".jsonl",
            filetypes=[("JSONL files", "*.jsonl"), ("All files", "*.*")],
        )
        if path:
            self.embed_output_var.set(path)

    def _embed_set_default_output(self, folder: Path) -> None:
        """Default the embeddings JSONL path next to the data, if unset."""
        if not self.embed_output_var.get().strip():
            slug = re.sub(r"[^A-Za-z0-9_.-]+", "_", folder.name).strip("_") or "run"
            # Keep embeddings next to the data (matches the annotate tab).
            self.embed_output_var.set(str(folder / f"{slug}_embeddings.jsonl"))

    def _embed_auto_detect_labels(self, folder: Path) -> None:
        """Auto-populate labels CSV if a .csv file exists in or beside the folder."""
        if self.embed_labels_csv_var.get().strip():
            self._embed_refresh_color_columns()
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
                self._embed_refresh_color_columns()
                return
        # Fallback: any single CSV in the folder
        csvs = [p for p in folder.iterdir() if p.suffix.lower() == ".csv"]
        if len(csvs) == 1:
            self.embed_labels_csv_var.set(str(csvs[0]))
            self._embed_refresh_color_columns()

    def _embed_refresh_color_columns(self) -> None:
        """Populate the 'Color by' dropdown from the CSV header or embeddings."""
        columns: list[str] = []
        csv_str = self.embed_labels_csv_var.get().strip()
        if csv_str:
            try:
                columns = csv_columns(Path(csv_str).expanduser())
            except Exception:  # noqa: BLE001 - a bad CSV just yields no columns.
                columns = []
        if not columns:
            # Fall back to columns stored in already-embedded records.
            output_str = self.embed_output_var.get().strip()
            if output_str:
                output_file = Path(output_str).expanduser()
                if output_file.exists():
                    try:
                        for record in load_embeddings_jsonl(output_file).values():
                            row = record.get("row")
                            if isinstance(row, dict):
                                for key in row:
                                    if key not in columns:
                                        columns.append(key)
                    except Exception:  # noqa: BLE001
                        columns = []
        values = ["(none)", *columns]
        self.embed_color_menu.configure(values=values)
        current = self.embed_color_by_var.get()
        # Prefer the first real column so a plot is colored by default; only
        # upgrade the placeholder or an invalid selection (an explicitly chosen
        # real column is left alone across refreshes).
        if columns and (current == "(none)" or current not in values):
            self.embed_color_by_var.set(columns[0])
        elif current not in values:
            self.embed_color_by_var.set("(none)")

    def _embed_on_color_change(self, _value: str | None = None) -> None:
        """Re-render the plot with the newly chosen color column, if one exists."""
        # Cheap because cached UMAP coords are reused — only the grouping changes.
        output_str = self.embed_output_var.get().strip()
        if output_str and Path(output_str).expanduser().exists():
            self._embed_visualize()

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
            self._embed_refresh_color_columns()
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
        """Append a line to the Embed tab's log box."""
        self.embed_log_text.configure(state="normal")
        current = self.embed_log_text.get("1.0", "end").strip()
        next_text = f"{current}\n{message}".strip() if current else message
        self.embed_log_text.delete("1.0", "end")
        self.embed_log_text.insert("1.0", next_text)
        self.embed_log_text.see("end")
        self.embed_log_text.configure(state="disabled")

    def _embed_start(self) -> None:
        """Validate inputs and launch the background embedding worker."""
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
        """Request the embedding worker to stop after the current file."""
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
        """Background thread: embed pending files, posting events to the queue."""
        try:
            files = discover_files(folder, media_type, recursive)
            if not files:
                self.embed_event_queue.put(("done", f"No {media_type} files found in {folder}."))
                return

            # Load CSV metadata if provided (optional, best-effort: unmatched
            # rows are ignored and unmatched files stay unlabeled). Every
            # non-filename column is kept so any can later color the plot.
            rows: dict[str, dict[str, str]] = {}
            if labels_csv:
                keys = {file_key(p, folder, recursive) for p in files}
                rows = load_rows_lenient(labels_csv, keys)
                if len(rows) < len(keys):
                    self.embed_event_queue.put((
                        "log",
                        f"Labels CSV matched {len(rows)}/{len(keys)} file(s); "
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
                    "row": rows.get(key, {}),
                    "embedding": vector,
                }
                append_embedding_jsonl(output_file, record)
                self.embed_event_queue.put(("progress", (idx / len(pending)) * 100))

            self.embed_event_queue.put(("done", f"Done. Embeddings saved to {output_file}"))
        except Exception as exc:
            self.embed_event_queue.put(("error", str(exc)))

    def _embed_visualize(self) -> None:
        """Kick off a background UMAP projection of the saved embeddings."""
        output_str = self.embed_output_var.get().strip()
        if not output_str:
            messagebox.showerror("Visualize", "No output JSONL file selected.")
            return
        output_file = Path(output_str).expanduser().resolve()
        if not output_file.exists():
            messagebox.showerror("Visualize", f"File not found: {output_file}")
            return

        color_choice = self.embed_color_by_var.get()
        color_by = None if color_choice in ("", "(none)") else color_choice

        self.embed_status_var.set("Running UMAP projection…")
        self.visualize_btn.configure(state="disabled")
        self.update_idletasks()

        threading.Thread(
            target=self._embed_visualize_worker,
            args=(output_file, color_by),
            daemon=True,
        ).start()

    def _embed_visualize_worker(self, output_file: Path, color_by: str | None) -> None:
        """Run UMAP in background thread and post result to event queue."""
        try:
            records = list(load_embeddings_jsonl(output_file).values())
            if len(records) < 4:
                self.embed_event_queue.put(("log", "Need at least 4 embedded files to run UMAP."))
                self.embed_event_queue.put(("viz_done", None))
                return

            cache = umap_cache_path(output_file)
            fig = visualize_embeddings(records, color_by=color_by, cache_path=cache)
            self.embed_event_queue.put(("viz_done", fig))
        except Exception as exc:
            self.embed_event_queue.put(("log", f"Visualization failed: {exc}"))
            self.embed_event_queue.put(("viz_done", None))

    def _embed_poll_events(self) -> None:
        """Drain the Embed tab's event queue on the main thread (re-armed via after)."""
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
        """Re-enable controls, refresh color columns, and auto-visualize."""
        self.embed_start_btn.configure(state="normal")
        self.embed_stop_btn.configure(state="disabled")
        # Refresh the color columns (freshly embedded records carry metadata),
        # then auto-visualize if there's an output file with enough records.
        self._embed_refresh_color_columns()
        output_str = self.embed_output_var.get().strip()
        if output_str:
            output_file = Path(output_str).expanduser().resolve()
            if output_file.exists():
                self.after(200, self._embed_visualize)

    def _build_inputs(self, parent: ctk.CTkFrame) -> None:
        """Build the inputs panel: folder, CSV, options, collapsible paths, instruction."""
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

        # Output & state files (collapsed by default — defaults live in the
        # chosen data folder, so most users never need to open this).
        self.paths_toggle_button = ctk.CTkButton(
            panel,
            text="▸  Output & state files",
            anchor="w",
            width=220,
            height=26,
            fg_color="transparent",
            hover_color=("gray85", "gray25"),
            text_color=("gray30", "gray70"),
            font=ctk.CTkFont(size=12),
            command=self._toggle_paths_section,
        )
        self.paths_toggle_button.grid(row=3, column=0, columnspan=3, sticky="w", padx=8)

        self.paths_frame = ctk.CTkFrame(panel, fg_color="transparent")
        self.paths_frame.grid(row=4, column=0, columnspan=3, sticky="ew")
        self.paths_frame.columnconfigure(1, weight=1)

        ctk.CTkLabel(self.paths_frame, text="Output file", font=ctk.CTkFont(size=13)).grid(
            row=0, column=0, sticky="w", **pad
        )
        ctk.CTkEntry(self.paths_frame, textvariable=self.output_file_var, height=32).grid(
            row=0, column=1, sticky="ew", pady=6, padx=(0, 6)
        )
        ctk.CTkButton(
            self.paths_frame, text="Browse", width=90, command=self._browse_output
        ).grid(row=0, column=2, padx=(0, 12), pady=6)

        ctk.CTkLabel(self.paths_frame, text="State file", font=ctk.CTkFont(size=13)).grid(
            row=1, column=0, sticky="w", **pad
        )
        ctk.CTkEntry(self.paths_frame, textvariable=self.state_file_var, height=32).grid(
            row=1, column=1, sticky="ew", pady=6, padx=(0, 6)
        )
        ctk.CTkButton(
            self.paths_frame, text="Browse", width=90, command=self._browse_state
        ).grid(row=1, column=2, padx=(0, 12), pady=6)

        # Collapsed by default.
        self.paths_frame.grid_remove()

        # Instruction
        ctk.CTkLabel(panel, text="Instruction", font=ctk.CTkFont(size=13)).grid(
            row=5, column=0, sticky="nw", padx=12, pady=(10, 6)
        )
        self.instruction_text = ctk.CTkTextbox(panel, height=90, corner_radius=6)
        self.instruction_text.grid(
            row=5, column=1, columnspan=2, sticky="ew", pady=(10, 6), padx=(0, 12)
        )
        self._bind_local_scroll(self.instruction_text)

        # Action button (the run controls live under the Annotation Spec panel).
        actions = ctk.CTkFrame(panel, fg_color="transparent")
        actions.grid(row=6, column=1, columnspan=2, sticky="ew", pady=(6, 14), padx=(0, 12))

        self.preview_button = ctk.CTkButton(
            actions, text="Preview Files", width=120, command=self.preview
        )
        self.preview_button.grid(row=0, column=0, padx=(0, 8))

    def _build_spec(self, parent: ctk.CTkFrame) -> None:
        """Build the Annotation Spec panel: collapsible editor + run controls."""
        panel = ctk.CTkFrame(parent, corner_radius=10)
        panel.grid(row=2, column=0, sticky="ew", padx=20, pady=(0, 10))
        panel.columnconfigure(0, weight=1)

        # ── Header: collapse toggle + Propose / Approve actions ──────────────
        header_row = ctk.CTkFrame(panel, fg_color="transparent")
        header_row.grid(row=0, column=0, sticky="ew", padx=12, pady=(10, 2))
        header_row.columnconfigure(0, weight=1)
        self.spec_toggle_button = ctk.CTkButton(
            header_row,
            text="▾  Annotation Spec",
            anchor="w",
            width=200,
            height=28,
            fg_color="transparent",
            hover_color=("gray85", "gray25"),
            text_color=("gray10", "gray90"),
            font=ctk.CTkFont(size=13, weight="bold"),
            command=self._toggle_spec_section,
        )
        self.spec_toggle_button.grid(row=0, column=0, sticky="w")
        self.propose_button = ctk.CTkButton(
            header_row, text="Propose with Gemini", width=160,
            command=self._propose_spec,
        )
        self.propose_button.grid(row=0, column=1, sticky="e", padx=(0, 8))
        self.approve_button = ctk.CTkButton(
            header_row, text="Approve & Build Table", width=170,
            fg_color=("#16a34a", "#15803d"), hover_color=("#15803d", "#166534"),
            command=self._approve_spec,
        )
        self.approve_button.grid(row=0, column=2, sticky="e")

        # ── Collapsible body ─────────────────────────────────────────────────
        self.spec_body = ctk.CTkFrame(panel, fg_color="transparent")
        self.spec_body.grid(row=1, column=0, sticky="ew")
        self.spec_body.columnconfigure(0, weight=1)
        body = self.spec_body

        ctk.CTkLabel(
            body,
            text=(
                "Click Propose to let Gemini design the rewritten instruction and "
                "the output fields from your instruction (and CSV, if any). Review "
                "and edit below, then Approve to build the results table."
            ),
            font=ctk.CTkFont(size=11),
            text_color=("gray50", "gray70"),
            justify="left",
            wraplength=1000,
        ).grid(row=0, column=0, sticky="w", padx=12, pady=(0, 8))

        # ── Rewritten instruction ────────────────────────────────────────────
        ctk.CTkLabel(
            body, text="Rewritten instruction", font=ctk.CTkFont(size=12, weight="bold")
        ).grid(row=1, column=0, sticky="w", padx=12, pady=(0, 2))
        self.spec_instruction_text = ctk.CTkTextbox(body, height=110, corner_radius=6)
        self.spec_instruction_text.grid(row=2, column=0, sticky="ew", padx=12, pady=(0, 8))
        self._bind_local_scroll(self.spec_instruction_text)

        # ── CSV columns used ─────────────────────────────────────────────────
        cols_row = ctk.CTkFrame(body, fg_color="transparent")
        cols_row.grid(row=3, column=0, sticky="ew", padx=12, pady=(0, 8))
        ctk.CTkLabel(
            cols_row, text="CSV columns used:", font=ctk.CTkFont(size=12, weight="bold")
        ).grid(row=0, column=0, sticky="w", padx=(0, 6))
        self.spec_columns_label = ctk.CTkLabel(
            cols_row, text="(none — media only)", font=ctk.CTkFont(size=12),
            text_color=("gray40", "gray60"),
        )
        self.spec_columns_label.grid(row=0, column=1, sticky="w")

        # ── Output fields editor ─────────────────────────────────────────────
        fields_header = ctk.CTkFrame(body, fg_color="transparent")
        fields_header.grid(row=4, column=0, sticky="ew", padx=12, pady=(0, 2))
        fields_header.columnconfigure(0, weight=1)
        ctk.CTkLabel(
            fields_header, text="Output fields", font=ctk.CTkFont(size=12, weight="bold")
        ).grid(row=0, column=0, sticky="w")
        ctk.CTkButton(
            fields_header, text="+ Add field", width=100,
            fg_color="gray50", hover_color="gray40",
            command=lambda: self._add_field_row(),
        ).grid(row=0, column=1, sticky="e")

        # Column captions for the field rows
        caption = ctk.CTkFrame(body, fg_color="transparent")
        caption.grid(row=5, column=0, sticky="ew", padx=12, pady=(0, 2))
        for col, (text, width) in enumerate(
            [("Name", 160), ("Type", 110), ("Values (string only)", 220),
             ("Description", 280), ("", 40)]
        ):
            lbl = ctk.CTkLabel(
                caption, text=text, font=ctk.CTkFont(size=10),
                text_color=("gray45", "gray65"), width=width, anchor="w",
            )
            lbl.grid(row=0, column=col, sticky="w", padx=(0, 6))

        self.fields_container = ctk.CTkFrame(body, fg_color="transparent")
        self.fields_container.grid(row=6, column=0, sticky="ew", padx=12, pady=(0, 8))

        # Start with the default fields so the table has columns before a run.
        self._render_field_rows(DEFAULT_OUTPUT_FIELDS)

        # ── Run controls (Start / Stop / progress), always visible ───────────
        run_actions = ctk.CTkFrame(panel, fg_color="transparent")
        run_actions.grid(row=2, column=0, sticky="ew", padx=12, pady=(8, 14))
        run_actions.columnconfigure(2, weight=1)

        self.start_button = ctk.CTkButton(
            run_actions,
            text="Start / Resume",
            width=140,
            fg_color=("#2563eb", "#1d4ed8"),
            hover_color=("#1d4ed8", "#1e40af"),
            command=self.start,
        )
        self.start_button.grid(row=0, column=0, padx=(0, 8))
        self.stop_button = ctk.CTkButton(
            run_actions,
            text="Stop After Current",
            width=140,
            fg_color=("gray60", "gray40"),
            hover_color=("gray50", "gray30"),
            state="disabled",
            command=self.stop,
        )
        self.stop_button.grid(row=0, column=1, padx=(0, 16))
        self.progress_bar = ctk.CTkProgressBar(run_actions, height=14)
        self.progress_bar.grid(row=0, column=2, sticky="ew")
        self.progress_bar.set(0)

    # ── Spec editor helpers ───────────────────────────────────────────────────

    def _bind_local_scroll(self, textbox: ctk.CTkTextbox) -> None:
        """Keep mouse-wheel scrolling inside *textbox* instead of the page.

        Same trick as the results table: bind on the inner tk.Text instance and
        return "break" so the CTkScrollableFrame's ``bind_all`` handler (the
        "all" bindtag, dispatched last) does not also scroll the page.
        """
        inner = getattr(textbox, "_textbox", textbox)

        def handler(event: tk.Event) -> str:
            if event.num == 4:
                delta = -1
            elif event.num == 5:
                delta = 1
            else:
                delta = -1 if event.delta > 0 else 1
            inner.yview_scroll(delta, "units")
            return "break"

        for sequence in ("<MouseWheel>", "<Button-4>", "<Button-5>"):
            inner.bind(sequence, handler)

    def _toggle_paths_section(self) -> None:
        """Show/hide the output & state file rows."""
        self._paths_collapsed = not self._paths_collapsed
        if self._paths_collapsed:
            self.paths_frame.grid_remove()
            self.paths_toggle_button.configure(text="▸  Output & state files")
        else:
            self.paths_frame.grid()
            self.paths_toggle_button.configure(text="▾  Output & state files")

    def _toggle_spec_section(self) -> None:
        """Toggle the collapsible Annotation Spec body."""
        self._set_spec_collapsed(not self._spec_collapsed)

    def _set_spec_collapsed(self, collapsed: bool) -> None:
        """Collapse or expand the spec body and update the chevron label."""
        self._spec_collapsed = collapsed
        if collapsed:
            self.spec_body.grid_remove()
            self.spec_toggle_button.configure(text="▸  Annotation Spec")
        else:
            self.spec_body.grid()
            self.spec_toggle_button.configure(text="▾  Annotation Spec")

    def _render_field_rows(self, fields: list[dict[str, Any]]) -> None:
        """Replace the output-field editor rows with one row per field in *fields*."""
        for child in self.fields_container.winfo_children():
            child.destroy()
        self._field_rows.clear()
        for field_def in fields:
            self._add_field_row(field_def)

    def _add_field_row(self, field_def: dict[str, Any] | None = None) -> None:
        """Append one editable output-field row (name/type/values/description)."""
        field_def = field_def or {"name": "", "type": "string", "description": ""}
        row = ctk.CTkFrame(self.fields_container, fg_color="transparent")
        row.grid(sticky="ew", pady=2)

        name_entry = ctk.CTkEntry(row, width=160)
        name_entry.insert(0, str(field_def.get("name", "")))
        name_entry.grid(row=0, column=0, padx=(0, 6))

        type_menu = ctk.CTkOptionMenu(
            row, width=110, values=["string", "number", "integer", "boolean"]
        )
        type_menu.set(field_def.get("type", "string"))
        type_menu.grid(row=0, column=1, padx=(0, 6))

        enum_entry = ctk.CTkEntry(row, width=220, placeholder_text="comma,separated")
        enum_values = field_def.get("enum_values") or []
        if enum_values:
            enum_entry.insert(0, ", ".join(str(v) for v in enum_values))
        enum_entry.grid(row=0, column=2, padx=(0, 6))

        desc_entry = ctk.CTkEntry(row, width=280)
        desc_entry.insert(0, str(field_def.get("description", "")))
        desc_entry.grid(row=0, column=3, padx=(0, 6))

        record: dict[str, Any] = {
            "frame": row,
            "name": name_entry,
            "type": type_menu,
            "enum": enum_entry,
            "desc": desc_entry,
        }
        remove_btn = ctk.CTkButton(
            row, text="✕", width=36, fg_color="gray50", hover_color="gray40",
            command=lambda: self._remove_field_row(record),
        )
        remove_btn.grid(row=0, column=4)
        self._field_rows.append(record)

    def _remove_field_row(self, record: dict[str, Any]) -> None:
        """Delete one output-field row from the editor."""
        record["frame"].destroy()
        if record in self._field_rows:
            self._field_rows.remove(record)

    def _read_spec_from_editor(self) -> dict[str, Any]:
        """Build a spec dict from the editor widgets (instruction + output fields)."""
        instruction = self.spec_instruction_text.get("1.0", "end").strip()
        output_fields: list[dict[str, Any]] = []
        for record in self._field_rows:
            name = record["name"].get().strip()
            if not name:
                continue
            ftype = record["type"].get()
            field_def: dict[str, Any] = {
                "name": name,
                "type": ftype,
                "description": record["desc"].get().strip(),
            }
            enum_raw = record["enum"].get().strip()
            if ftype == "string" and enum_raw:
                values = [v.strip() for v in enum_raw.split(",") if v.strip()]
                if values:
                    field_def["enum_values"] = values
            output_fields.append(field_def)
        return {
            "instruction": instruction,
            "input_columns": self._proposed_input_columns,
            "output_fields": output_fields,
        }

    def _show_spec_in_editor(self, spec: dict[str, Any]) -> None:
        """Populate the editor widgets (instruction, columns, fields) from *spec*."""
        self._proposed_input_columns = spec.get("input_columns", []) or []
        self.spec_instruction_text.delete("1.0", "end")
        self.spec_instruction_text.insert("1.0", spec.get("instruction", ""))
        cols = [str(c.get("name", "")) for c in self._proposed_input_columns]
        self.spec_columns_label.configure(
            text=", ".join(cols) if cols else "(none — media only)"
        )
        self._render_field_rows(spec.get("output_fields", []) or [])

    def _build_table(self, parent: ctk.CTkFrame) -> None:
        """Build the results Treeview (columns are configured dynamically later)."""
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

        self.tree = ttk.Treeview(
            tree_frame, columns=(), show="headings", selectmode="browse", height=12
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

        self._configure_tree_columns([f["name"] for f in DEFAULT_OUTPUT_FIELDS])

    def _configure_tree_columns(self, output_field_names: list[str]) -> None:
        """Rebuild the table columns as status + filename + fields + parse_error."""
        columns = ["status", "filename", *output_field_names, "parse_error"]
        self.tree_columns = tuple(columns)
        self.tree.configure(columns=columns)
        centered = {"status", "confidence"}
        widths = {"status": 70, "filename": 220, "parse_error": 150}
        for col in columns:
            anchor = "center" if col in centered else "w"
            heading = (
                "Status" if col == "status"
                else "File" if col == "filename"
                else "Parse Error" if col == "parse_error"
                else col.replace("_", " ").title()
            )
            self.tree.heading(col, text=heading, anchor=anchor)
            width = widths.get(col, 160)
            self.tree.column(col, width=width, minwidth=60, stretch=True, anchor=anchor)

    def _build_log(self, parent: ctk.CTkFrame) -> None:
        """Build the bottom 'Selected Result / Log' panel."""
        panel = ctk.CTkFrame(parent, corner_radius=10)
        panel.grid(row=4, column=0, sticky="ew", padx=20, pady=(0, 20))
        panel.columnconfigure(0, weight=1)
        ctk.CTkLabel(
            panel, text="Selected Result / Log", font=ctk.CTkFont(size=13, weight="bold")
        ).grid(row=0, column=0, sticky="w", padx=12, pady=(10, 4))
        self.detail_text = ctk.CTkTextbox(panel, height=140, corner_radius=6, state="disabled")
        self.detail_text.grid(row=1, column=0, sticky="ew", padx=12, pady=(0, 12))
        self._bind_local_scroll(self.detail_text)

    def _browse_folder(self) -> None:
        """Pick the data folder and seed default run paths (loading prior state)."""
        folder = filedialog.askdirectory(title="Choose data folder")
        if folder:
            self.input_folder_var.set(folder)
            self._set_default_run_paths(Path(folder))

    def _browse_csv(self) -> None:
        """Pick the labels CSV for the annotate run."""
        path = filedialog.askopenfilename(
            title="Choose labels CSV",
            filetypes=[("CSV files", "*.csv"), ("All files", "*.*")],
        )
        if path:
            self.labels_csv_var.set(path)

    def _browse_output(self) -> None:
        """Pick the results JSONL output path."""
        path = filedialog.asksaveasfilename(
            title="Choose output JSONL file",
            defaultextension=".jsonl",
            filetypes=[("JSONL files", "*.jsonl"), ("All files", "*.*")],
        )
        if path:
            self.output_file_var.set(path)

    def _browse_state(self) -> None:
        """Pick the JSON state file path."""
        path = filedialog.asksaveasfilename(
            title="Choose state JSON file",
            defaultextension=".json",
            filetypes=[("JSON files", "*.json"), ("All files", "*.*")],
        )
        if path:
            self.state_file_var.set(path)

    def _set_default_run_paths(self, folder: Path, *, load_from_state: bool = True) -> None:
        """Seed output/state paths for *folder* and optionally restore prior settings."""
        slug = re.sub(r"[^A-Za-z0-9_.-]+", "_", folder.name).strip("_") or "run"
        # Default: keep results/state next to the data. Fall back to a previous
        # run's location (the legacy ./runs folder) so existing runs still
        # resume automatically.
        in_folder = (folder / f"{slug}_results.jsonl", folder / f"{slug}_state.json")
        legacy = (
            Path.cwd() / "runs" / f"{slug}_results.jsonl",
            Path.cwd() / "runs" / f"{slug}_state.json",
        )
        output_path, state_path = in_folder
        if not in_folder[1].exists() and legacy[1].exists():
            output_path, state_path = legacy
        if not self.output_file_var.get().strip():
            self.output_file_var.set(str(output_path))
        if not self.state_file_var.get().strip():
            self.state_file_var.set(str(state_path))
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

        # Restore the recursive flag so a previously recursive run re-populates
        # without the user having to toggle it first. Older state files did not
        # persist it, so infer it from processed keys (recursive keys are
        # relative paths that contain "/").
        recursive = state.get("recursive")
        if recursive is None:
            processed = state.get("processed", {})
            recursive = any("/" in str(key) for key in processed)
        self.recursive_var.set(bool(recursive))

        # Auto-run preview
        self.after(100, self.preview)

    def _set_text(self, widget: ctk.CTkTextbox, value: str) -> None:
        """Replace a read-only textbox's contents with *value*."""
        widget.configure(state="normal")
        widget.delete("1.0", "end")
        widget.insert("1.0", value)
        widget.configure(state="disabled")

    def _append_log(self, message: str) -> None:
        """Append a line to the annotate tab's detail/log box."""
        self.detail_text.configure(state="normal")
        current = self.detail_text.get("1.0", "end").strip()
        next_text = f"{current}\n{message}".strip() if current else message
        self.detail_text.delete("1.0", "end")
        self.detail_text.insert("1.0", next_text)
        self.detail_text.see("end")
        self.detail_text.configure(state="disabled")

    def _instruction(self) -> str:
        """Return the trimmed text from the instruction box."""
        return self.instruction_text.get("1.0", "end").strip()

    def _paths(self, *, require_instruction: bool) -> dict[str, Any]:
        """Collect and validate all run inputs from the widgets into a dict."""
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
        """Parse *value* as an int ≥ 1, raising ConfigError otherwise."""
        try:
            parsed = int(value)
        except ValueError as exc:
            raise ConfigError(f"{name} must be a number.") from exc
        if parsed < 1:
            raise ConfigError(f"{name} must be at least 1.")
        return parsed

    def _parse_nonnegative_int(self, value: str, name: str) -> int:
        """Parse *value* as an int ≥ 0, raising ConfigError otherwise."""
        try:
            parsed = int(value)
        except ValueError as exc:
            raise ConfigError(f"{name} must be a number.") from exc
        if parsed < 0:
            raise ConfigError(f"{name} cannot be negative.")
        return parsed

    def _load_items(self, paths: dict[str, Any]) -> list[MediaItem]:
        """Discover media files and pair each with its CSV row (raises if none)."""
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
        rows = load_rows(paths["labels_csv"], {key for _, key in keyed})
        return [
            MediaItem(path=path, key=key, row=rows.get(key, {}))
            for path, key in keyed
        ]

    def _load_results(self, output_file: Path) -> dict[str, dict[str, Any]]:
        """Return previously written results keyed by filename."""
        return load_jsonl_by_filename(output_file)

    def preview(self) -> None:
        """Load files + prior state into the table (and spec, on resume)."""
        try:
            paths = self._paths(require_instruction=False)
            items = self._load_items(paths)
            state = load_state(paths["state_file"])
            results = self._load_results(paths["output_file"])
            saved_spec = state.get("annotation_spec")
            spec_note = ""
            if isinstance(saved_spec, dict):
                error = validate_spec(saved_spec, set(csv_columns(paths["labels_csv"])))
                if error is None:
                    # A previously designed/approved spec: load it and treat it
                    # as approved so a resumed run does not need re-proposing.
                    self.current_spec = saved_spec
                    self._spec_approved = True
                    self._show_spec_in_editor(saved_spec)
                    self._configure_tree_columns(
                        [f["name"] for f in saved_spec["output_fields"]]
                    )
                    # Resuming a known folder: collapse the spec so the user can
                    # Start right away (expand the header to review/edit it).
                    self._set_spec_collapsed(True)
                    spec_note = " Spec loaded from a previous run (section collapsed)."
            self._populate_table(items, state, results)
            processed_count = len(state.get("processed", {}))
            self.status_var.set(
                f"Found {len(items)} file(s). Already processed: {processed_count}.{spec_note}"
            )
        except Exception as exc:  # noqa: BLE001 - show UI errors compactly.
            messagebox.showerror("Preview failed", str(exc))

    def _populate_table(
        self,
        items: list[MediaItem],
        state: dict[str, Any],
        results: dict[str, dict[str, Any]],
    ) -> None:
        """Fill the table: one row per item, with any existing result values."""
        self.tree.delete(*self.tree.get_children())
        self.row_payloads.clear()
        processed = state.get("processed", {})
        field_cols = self.tree_columns[2:-1]
        for item in items:
            row = results.get(item.key)
            response = (row or {}).get("response") or {}
            parse_error = (row or {}).get("parse_error")
            status = "Done" if item.key in processed else "Pending"
            values = [status, item.key]
            for name in field_cols:
                value = response.get(name, "")
                values.append("" if value is None else str(value))
            values.append(parse_error or "")
            self.tree.insert("", "end", iid=item.key, values=values)
            self.row_payloads[item.key] = row or {
                "filename": item.key,
                "row": item.row,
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
        """Show the selected row's full result record as JSON in the detail box."""
        selected = self.tree.selection()
        if not selected:
            return
        payload = self.row_payloads.get(selected[0], {})
        self._set_text(
            self.detail_text,
            json.dumps(payload, ensure_ascii=False, indent=2),
        )

    def _set_row_status(self, key: str, status: str) -> None:
        """Update only the Status cell of the row identified by *key*."""
        if not self.tree.exists(key):
            return
        values = list(self.tree.item(key, "values"))
        if values:
            values[0] = status
            self.tree.item(key, values=values)
            self.tree.see(key)

    def _set_row_result(self, key: str, result: dict[str, Any]) -> None:
        """Fill a row's field cells from a completed *result* record."""
        if not self.tree.exists(key):
            return
        response = result.get("response") or {}
        field_cols = self.tree_columns[2:-1]
        values = [
            "Done" if not result.get("parse_error") else "Parse issue",
            key,
        ]
        for name in field_cols:
            value = response.get(name, "")
            values.append("" if value is None else str(value))
        values.append(result.get("parse_error") or "")
        self.tree.item(key, values=values)
        self.row_payloads[key] = result
        self.tree.see(key)

    def start(self) -> None:
        """Auto-approve the spec if needed, then launch the annotation worker."""
        if self.worker_thread and self.worker_thread.is_alive():
            return
        if not self._require_api_key():
            return
        try:
            paths = self._paths(require_instruction=True)
            items = self._load_items(paths)
            state = load_state(paths["state_file"])
            results = self._load_results(paths["output_file"])
        except Exception as exc:  # noqa: BLE001 - show UI errors compactly.
            messagebox.showerror("Cannot start", str(exc))
            return

        # Auto-approve a proposed/edited spec so a forgotten Approve click does
        # not block the run. Only fall back to proposing when the editor holds
        # no usable spec yet (e.g. nothing has been proposed).
        if not self._spec_approved or self.current_spec is None:
            spec = self._read_spec_from_editor()
            if validate_spec(spec, set(csv_columns(paths["labels_csv"]))) is None:
                self._mark_spec_approved(spec, state, paths["state_file"])
                self._append_log("Spec auto-approved on Start.")
            else:
                messagebox.showinfo(
                    "Designing a spec first",
                    "There is no annotation spec yet. Proposing one with Gemini — "
                    "review the instruction and output fields, then click Start "
                    "again (Approve is optional).",
                )
                self._propose_spec()
                return

        spec = self.current_spec
        self._populate_table(items, state, results)

        self.stop_event.clear()
        self.start_button.configure(state="disabled")
        self.preview_button.configure(state="disabled")
        self.stop_button.configure(state="normal")
        self.progress_bar.set(0)
        self.status_var.set("Starting run...")
        self._append_log("Starting run.")

        self.worker_thread = threading.Thread(
            target=self._worker,
            args=(paths, items, spec),
            daemon=True,
        )
        self.worker_thread.start()

    def stop(self) -> None:
        """Request the annotation worker to stop after the current file."""
        self.stop_event.set()
        self.status_var.set("Stop requested. Waiting for the current file to finish.")

    def _worker(
        self, paths: dict[str, Any], items: list[MediaItem], spec: dict[str, Any]
    ) -> None:
        """Background thread: annotate pending files with *spec*, posting events."""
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
                recursive=paths["recursive"],
            )

            state["annotation_spec"] = spec
            save_state(paths["state_file"], state)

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
                        spec=spec,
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

    def _propose_spec(self) -> None:
        """Design (or build a default) annotation spec and show it for review."""
        if self.propose_thread and self.propose_thread.is_alive():
            return
        try:
            paths = self._paths(require_instruction=True)
        except ConfigError as exc:
            messagebox.showerror("Cannot propose", str(exc))
            return

        columns = csv_columns(paths["labels_csv"])
        sample_rows = csv_sample_rows(paths["labels_csv"])

        if not paths["rewrite"]:
            # No API call: build a default spec straight from the instruction.
            spec = default_spec(paths["instruction"], columns)
            self._on_spec_arrived(spec)
            self.status_var.set(
                "Default spec proposed (rewrite off). Review and Approve."
            )
            return

        if not self._require_api_key():
            return

        self.propose_button.configure(state="disabled")
        self.status_var.set("Asking Gemini to design the annotation spec…")
        self._append_log("Designing annotation spec.")
        self.propose_thread = threading.Thread(
            target=self._propose_worker,
            args=(paths, columns, sample_rows),
            daemon=True,
        )
        self.propose_thread.start()

    def _propose_worker(
        self,
        paths: dict[str, Any],
        columns: list[str],
        sample_rows: list[dict[str, str]],
    ) -> None:
        """Background thread: design a spec and post it (or an error) to the queue."""
        try:
            client = make_client()
            spec = self._design_spec_with_fallback(client, paths, columns, sample_rows)
            self.event_queue.put(("spec", spec))
        except RateLimitReached as exc:
            self.event_queue.put(("propose_error", f"Rate/quota limit: {exc}"))
        except Exception as exc:  # noqa: BLE001 - surface design errors in the UI.
            self.event_queue.put(("propose_error", str(exc)))

    def _design_spec_with_fallback(
        self,
        client: Any,
        paths: dict[str, Any],
        columns: list[str],
        sample_rows: list[dict[str, str]],
    ) -> dict[str, Any]:
        """Design a spec, trying the rewrite then process model, then a default."""
        for model in (DEFAULT_REWRITE_MODEL, DEFAULT_PROCESS_MODEL):
            self.event_queue.put((
                "status", f"Designing annotation spec with {model}...",
            ))
            try:
                spec = design_annotation_spec(
                    client,
                    raw_instruction=paths["instruction"],
                    media_type=paths["media_type"],
                    columns=columns,
                    sample_rows=sample_rows,
                    rewrite_model=model,
                    max_retries=3,
                    base_sleep_seconds=5.0,
                )
            except RateLimitReached:
                raise
            except Exception as exc:  # noqa: BLE001 - try next model or fallback.
                self.event_queue.put((
                    "log", f"Spec design with {model} failed: {exc}.",
                ))
                continue
            error = validate_spec(spec, set(columns))
            if error is not None:
                self.event_queue.put((
                    "log", f"Designed spec invalid ({error}); trying next model.",
                ))
                continue
            return spec
        self.event_queue.put((
            "log", "Spec design failed; falling back to default schema.",
        ))
        return default_spec(paths["instruction"], columns)

    def _poll_events(self) -> None:
        """Drain the annotate tab's event queue on the main thread (re-armed via after)."""
        try:
            while True:
                kind, payload = self.event_queue.get_nowait()
                if kind == "status":
                    self.status_var.set(str(payload))
                    self._append_log(str(payload))
                elif kind == "log":
                    self._append_log(str(payload))
                elif kind == "spec":
                    self._on_spec_arrived(payload)
                elif kind == "propose_error":
                    self.propose_button.configure(state="normal")
                    self.status_var.set("Spec proposal failed.")
                    self._append_log(str(payload))
                    messagebox.showerror("Spec proposal failed", str(payload))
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
        """Re-enable the annotate action buttons after a run ends."""
        self.start_button.configure(state="normal")
        self.preview_button.configure(state="normal")
        self.stop_button.configure(state="disabled")

    def _on_spec_arrived(self, spec: dict[str, Any]) -> None:
        """A proposed spec arrived: show it for review (not yet approved)."""
        self.propose_button.configure(state="normal")
        self._spec_approved = False
        self._set_spec_collapsed(False)  # expand so the proposal is visible
        self._show_spec_in_editor(spec)
        self.status_var.set(
            "Spec proposed — review the instruction and output fields, then "
            "click 'Approve & Build Table'."
        )

    def _mark_spec_approved(
        self, spec: dict[str, Any], state: dict[str, Any], state_path: Path
    ) -> None:
        """Accept *spec*: set it as current, build table columns, persist it."""
        self.current_spec = spec
        self._spec_approved = True
        self._configure_tree_columns([f["name"] for f in spec["output_fields"]])
        state["annotation_spec"] = spec
        save_state(state_path, state)

    def _approve_spec(self) -> None:
        """Validate the edited spec, build the results table, and save it."""
        try:
            paths = self._paths(require_instruction=False)
        except ConfigError as exc:
            messagebox.showerror("Cannot approve", str(exc))
            return

        spec = self._read_spec_from_editor()
        error = validate_spec(spec, set(csv_columns(paths["labels_csv"])))
        if error is not None:
            messagebox.showerror("Invalid spec", error)
            return

        try:
            state = load_state(paths["state_file"])
            self._mark_spec_approved(spec, state, paths["state_file"])
            items = self._load_items(paths)
            results = self._load_results(paths["output_file"])
            self._populate_table(items, state, results)
            self.status_var.set(
                "Spec approved — Results table ready. Click Start / Resume."
            )
        except Exception as exc:  # noqa: BLE001 - surface UI errors compactly.
            messagebox.showerror("Could not refresh table", str(exc))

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
        """Build one backend's key row (entry, Show, Save, Clear, status)."""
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
