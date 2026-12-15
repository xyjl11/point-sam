"""CSV export controls. Only the Tk thread reads widgets or displays results."""
from __future__ import annotations

import os
from pathlib import Path
import queue
import threading
import time
import tkinter as tk
from tkinter import ttk

from .annotations import FACILITY_IDS, LABEL_NAMES


def _run(events, stop, source, labels, fingerprint, count, destination):
    # Do not capture any widget here. Switching point clouds while this runs
    # cannot affect either the source identity or the labels being exported.
    last = -1.0

    def progress(fraction, message):
        nonlocal last
        now = time.monotonic()
        if now - last >= .12 or fraction >= 1.0:
            last = now
            events.put(("progress", (fraction, message)))

    try:
        from .export_csv import export_labeled_points
        result = export_labeled_points(source, labels, fingerprint, count, destination,
                                       progress=progress, cancelled=stop.is_set)
    except InterruptedError:
        events.put(("cancelled", None))
    except Exception as exc:
        events.put(("error", str(exc) or type(exc).__name__))
    else:
        events.put(("done", result))


class ExportPanel:
    def __init__(self, editor, block, legend):
        self.editor = editor
        self.busy = self._closed = False
        self.last_result = self._events = self._stop = None
        self._source_name = ""
        self.status = tk.StringVar(block)
        self.path = tk.StringVar(block)
        self.button = editor.v.desk.export_button(self)
        # Show the following rows only when there is export activity or a result.
        self.frame = tk.Frame(block, bg="#f2f7f7", padx=5, pady=2)
        row = tk.Frame(self.frame, bg="#f2f7f7")
        row.pack(fill="x")
        self.dismiss_button = ttk.Button(row, text="收起", width=5, command=self.frame.pack_forget)
        self.cancel_button = ttk.Button(row, text="取消导出", width=9, command=self.cancel)
        self.progress = ttk.Progressbar(row, maximum=100, length=72)
        msg = tk.Label(row, textvariable=self.status, bg="#f2f7f7", fg="#124c51",
                       anchor="w", justify="left", font=("Microsoft YaHei UI", 9))
        msg.pack(side="left", expand=True, fill="x")
        msg.bind("<Configure>", lambda event: msg.configure(wraplength=max(100, event.width - 3)))
        self.result_row = tk.Frame(self.frame, bg="#f2f7f7")
        ttk.Button(self.result_row, text="打开文件夹", command=self.open_directory).pack(side="right", padx=(5, 0))
        self.path_field = ttk.Entry(self.result_row, textvariable=self.path, state="readonly")
        self.path_field.pack(side="left", expand=True, fill="x")

    def _store(self):
        cloud = self.editor.v.cloud
        store = self.editor.store
        return (store if cloud is not None and not cloud.is_preview and store is not None
                and store.fingerprint == cloud.fingerprint and store.count == cloud.count else None)

    def refresh(self):
        enabled = not self._closed and not self.busy and self._store() is not None
        self.button.state(["!disabled" if enabled else "disabled"])

    def _show_status(self, active):
        self.frame.pack(fill="x", pady=(3, 0))
        self.result_row.pack_forget()
        if active:
            self.dismiss_button.pack_forget()
            self.cancel_button.state(["!disabled"])
            self.cancel_button.pack(side="right", padx=(4, 0))
            self.progress["value"] = 0
            self.progress.pack(side="right")
        else:
            self.cancel_button.pack_forget()
            self.progress.pack_forget()
            self.dismiss_button.pack(side="right")

    def start(self):
        if self._closed or self.busy:
            return False
        store = self._store()
        if store is None:
            return False
        self.last_result = None
        self.path.set("")
        try:
            # One byte per source point. Take this short in-memory copy before
            # yielding to the event loop so later edits cannot enter the export.
            labels = store.export_snapshot()
            if labels is None:
                self._show_status(False)
                self.status.set("还没有已确认的标注。请先选点并点击“只补未标”，黄色候选不会导出。")
                return False
            source = Path(self.editor.v.source).resolve()
            destination = self.editor.v.export_root
        except (MemoryError, OSError, ValueError, RuntimeError) as exc:
            self._show_status(False)
            self.status.set(f"无法准备导出。{str(exc) or '可用内存不足'}")
            return False
        self._source_name = source.name
        stop = self._stop = threading.Event()
        events = self._events = queue.SimpleQueue()
        self.busy = True
        self.refresh()
        self._show_status(True)
        self.status.set(f"正在导出 {source.name} 的已确认点，黄色候选不计入。")
        # Keep this worker alive long enough to clean its staging files if the
        # user closes the last window. It never schedules Tk callbacks.
        worker = threading.Thread(target=_run, name="csv-export", daemon=False,
                                  args=(events, stop, source, labels, store.fingerprint, store.count, destination))
        try:
            worker.start()
        except RuntimeError as exc:
            self._finish("error", str(exc))
            return False
        return True

    def cancel(self):
        if self.busy and self._stop is not None:
            self._stop.set()
            self.cancel_button.state(["disabled"])
            self.status.set(f"正在取消 {self._source_name} 的导出…")

    def _finish(self, kind, payload):
        self.busy = False
        self._events = self._stop = None
        self._show_status(False)
        if kind == "done":
            self.last_result = payload
            counts = payload.class_counts
            detail = "   ".join(f"{LABEL_NAMES[i]} {counts[i]:,}" for i in FACILITY_IDS)
            self.status.set(f"已导出 {self._source_name} 的 {payload.count:,} 点   ·   {detail}   ·   工程需另行保存")
            self.path.set(str(payload.csv_path))
            self.result_row.pack(fill="x", pady=(2, 0))
        elif kind == "cancelled":
            self.status.set(f"已取消 {self._source_name} 的导出。标注未更改。")
        else:
            self.status.set(f"未能导出 {self._source_name}。{payload}")
        self.refresh()

    def poll(self):
        if not self.busy or self._closed:
            return
        while True:
            try:
                kind, payload = self._events.get_nowait()
            except queue.Empty:
                return
            if kind != "progress":
                self._finish(kind, payload)
                return
            if not self._stop.is_set():
                fraction, message = payload
                self.progress["value"] = 100 * fraction
                self.status.set(f"{self._source_name}   ·   {fraction:.0%}   {message}")

    def open_directory(self):
        if self.last_result is not None:
            try:
                os.startfile(str(self.last_result.directory))
            except (AttributeError, OSError) as exc:
                self.status.set(f"无法打开文件夹。可复制下方的完整路径。{exc}")

    def shutdown(self):
        self._closed = True
        if self._stop is not None:
            self._stop.set()
