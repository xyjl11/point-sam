"""Hand the current full-density window to the independent Point-SAM trial."""
import threading
import time
import queue

from .side_detail import wall_bounds, wall_mask
from .sam_receive_ui import SamReceiver


def _discard_unpublished(path, discard):
    # File indexing or synchronisation on Windows can briefly lock an NPZ.
    # A leftover private trial file must not interrupt the annotator's event loop.
    try:
        discard(path)
    except OSError as exc:
        return f"未能清理未使用的快照 {path}（{exc}）。解除文件占用后可手动删除该快照。"
    return None


def _trial_start_error(log):
    # The child prints this marker only for an actionable startup error.
    # Other stderr (tracebacks/CUDA logs) stays in the log, not the status bar.
    try:
        with log.open("rb") as stream:
            head = stream.read(2048)
            stream.seek(0, 2)
            size = stream.tell()
            if size > len(head):
                stream.seek(max(len(head), size-2048))
                raw = head + b"\n" + stream.read(2048)
            else:
                raw = head
    except OSError:
        return ""
    prefix = "试验未启动 · "
    for line in reversed(raw.decode("utf-8-sig", errors="replace").splitlines()):
        if line.startswith(prefix) and line[len(prefix):].strip():
            return " ".join(line.split())[:180]
    return ""


class _Pending:
    """Own an unpublished snapshot until the Tk thread accepts it or cancels."""
    def __init__(self, key, discard, notify_cleanup=None):
        self.key, self.discard = key, discard
        self.notify_cleanup = notify_cleanup
        self.lock = threading.Lock()
        self.cancelled = False
        self.path = None

    def prepare(self, build):
        with self.lock:
            if self.cancelled:
                return
        path = build()
        with self.lock:
            if not self.cancelled:
                self.path = path
                return
        self._discard(path)

    def _discard(self, path):
        warning = _discard_unpublished(path, self.discard)
        if warning and self.notify_cleanup is not None:
            self.notify_cleanup(warning)

    def cancel(self):
        with self.lock:
            self.cancelled = True
            path, self.path = self.path, None
        if path is not None:
            self._discard(path)

    def take(self):
        with self.lock:
            path, self.path = self.path, None
        return path


class SamControls(SamReceiver):
    def _sam_selection(self):
        if getattr(getattr(self,"auto",None),"noise_preview",False):
            return None
        cloud = self.cloud
        part = self.current_section
        if (getattr(self, "_closed", False) or cloud is None or getattr(cloud, "is_preview", True)
                or not self.current_interval or part is None or getattr(self, "_picking_band", False)
                or not len(part["s"]) or not getattr(cloud, "fingerprint", "")):
            return None
        mode = self._active_side_mode()
        if mode == "overview":
            mode = "section"  # The marked local interval, never the overview sample.
        region = getattr(self, "side_region", None) if mode == "custom" else None
        width = self._wall_width()
        bounds = None if mode=="example" else wall_bounds(mode, region, width)
        source, sha, interval = self.source, cloud.fingerprint, tuple(self.current_interval)
        key = (str(source), sha, interval, mode, bounds)
        # Keep the immutable section object. Side zoom and label edits only
        # affect overlays; they do not change the full-density input.
        stamp = (self._seq["open"], self._seq["section"], id(part), key)
        return stamp, part, source, sha, interval, mode, bounds, region, width

    def _cancel_sam(self):
        req = getattr(self, "_sam_pending", None)
        if req is not None:
            self._sam_pending = None
            self._seq["sam"] += 1
            req.cancel()

    def _sync_sam(self):
        if not hasattr(self, "sam_button"):
            return
        selection = self._sam_selection()
        req = getattr(self, "_sam_pending", None)
        if req is not None and (selection is None or selection[0] != req.key):
            self._cancel_sam()
            req = None
        self.sam_button.configure(text="准备试验…" if req is not None else "智能点选本段")
        self.sam_button.state(["!disabled" if selection is not None and req is None else "disabled"])

    def open_sam_trial(self):
        from . import sam_bridge
        self._sync_sam()
        selection = self._sam_selection()
        if selection is None:
            self.state_var.set("请选择有原始点的区段，等全密度读取完成；若正在框取壁带，请先完成或取消。")
            return False
        stamp, part, source, sha, interval, mode, bounds, region, width = selection
        if getattr(self, "_sam_pending", None) is not None:
            return False
        self._poll_sam_windows(force=True)
        if not hasattr(self, "_sam_windows"):
            self._sam_windows = {}
        if stamp[-1] in self._sam_windows:
            self.state_var.set("这个区段和壁带的试验窗口已打开，可在任务栏切换。")
            return False
        if not hasattr(self, "_sam_cleanup_notices"):
            self._sam_cleanup_notices = queue.SimpleQueue()
        req = self._sam_pending = _Pending(stamp, sam_bridge.discard_snapshot,
                                           self._sam_cleanup_notices.put)
        self._seq["sam"] += 1
        def build():
            if mode == "example":
                from .viewer import _side_wall_mask
                mask = _side_wall_mask(part)
            else:
                mask = wall_mask(part, mode, region, width)
            return sam_bridge.write_snapshot(part, mask, source_path=source, source_sha256=sha,
                                             interval=interval, mode=mode, bounds=bounds)
        self._workers["sam"].put(("sam", self._seq["sam"]), lambda:req.prepare(build))
        self.state_var.set("正在提取当前区段和壁带的全密度原点，切换区段或壁带可取消本次打开。")
        self._sync_sam()
        return True

    def _sam_ready(self, err):
        from . import sam_bridge,sam_return
        self._sync_sam()  # Tk state can change between worker completion and poll.
        req = getattr(self, "_sam_pending", None)
        if req is None:
            return
        self._sam_pending = None
        path = req.take()
        if err or path is None:
            self._sam_launch_failed(err or "所选区段已变更，请重新打开。", path, sam_bridge)
        else:
            channel=None
            try:
                key = req.key[-1]
                channel=sam_return.open_channel(path,key[1])
                proc = sam_bridge.launch_trial(path,return_dir=channel)
            except (OSError, ValueError, RuntimeError) as exc:
                if channel is not None:
                    try:sam_return.release_channel(channel)
                    except (OSError,ValueError,RuntimeError):pass
                self._sam_launch_failed(str(exc), path, sam_bridge)
            else:
                if not hasattr(self,"_sam_channels"):self._sam_channels={}
                self._sam_channels[path]=channel
                self._sam_windows[key] = (proc, path)
                self.sam_last_snapshot, self.sam_last_process = path, proc
                self.state_var.set(f"已打开 s {key[2][0]:.2f} 至 {key[2][1]:.2f} 的智能点选窗口，完成后可传回候选修边。")
        self._sync_sam()

    def _sam_launch_failed(self, reason, path, bridge):
        msg = "智能点选未打开 · " + reason
        if path is not None:
            warning = _discard_unpublished(path, bridge.discard_snapshot)
            if warning:
                self.sam_last_cleanup_warning = warning
                msg += "  " + warning
        self.state_var.set(msg)

    def _poll_sam_windows(self, force=False):
        # A worker can finish writing an obsolete window AFTER navigation.
        # Only this Tk-thread poll renders cleanup notices, even if no child opened.
        notices = getattr(self, "_sam_cleanup_notices", None)
        if notices is not None:
            while True:
                try:
                    self.sam_last_cleanup_warning = notices.get_nowait()
                except queue.Empty:
                    break
                self.state_var.set(self.sam_last_cleanup_warning)
        running = getattr(self, "_sam_windows", None)
        now = time.monotonic()
        if not running or (not force and now < getattr(self, "_sam_check_after", 0)):
            return
        self._sam_check_after = now + .5
        from . import sam_return
        if getattr(self,"_sam_transfer",None) is not None:
            self._advance_sam_return()
        for key,(proc,path) in list(running.items()):
            channel=getattr(self,"_sam_channels",{}).get(path)
            if channel is not None:
                if channel in getattr(self,"_sam_ack_retries",{}) and not self._try_sam_ack(channel):
                    continue
                transfer=getattr(self,"_sam_transfer",None)
                if transfer is not None and transfer["channel"]==channel:
                    continue
                try:
                    request=sam_return.pending_request(channel)
                except (ValueError,OSError,RuntimeError) as exc:
                    self.state_var.set(f"暂时无法读取智能点选回传：{exc}")
                    request=None
                if request:
                    if transfer is None:
                        self._sam_begin_return(key,path,channel,request)
                    continue
            code = proc.poll()
            if code is not None:
                if channel is not None:
                    # Check again AFTER exit is observed. A child can publish
                    # and exit between the first pending check and proc.poll().
                    try:
                        request=sam_return.pending_request(channel)
                        if request:
                            if getattr(self,"_sam_transfer",None) is None:
                                self._sam_begin_return(key,path,channel,request)
                            continue
                        sam_return.release_channel(channel)
                    except (OSError,ValueError,RuntimeError) as exc:
                        self.state_var.set(f"回传目录暂未清理：{exc}")
                        continue
                    self._sam_channels.pop(path,None)
                del running[key]
                if code:
                    log = path.with_suffix(".log")
                    readable = _trial_start_error(log)
                    self.state_var.set((readable+"  " if readable else "")+
                                       f"智能点选进程已退出（代码 {code}），详见 {log}。")
