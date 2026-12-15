"""Receive snapshot-bound Point-SAM selections without writing annotations."""
import math
from tkinter import messagebox,TclError
from pathlib import Path

import numpy as np

from .side_detail import wall_mask,wall_bounds


def _same_roi(a,b):
    # Restoring the Tk interval can change a bound by one floating-point ULP.
    return (a is not None and b is not None and a[:2]==b[:2] and a[3:]==b[3:]
            and all(math.isclose(x,y,abs_tol=1e-10,rel_tol=0) for x,y in zip(a[2],b[2])))


def map_candidate(part,ids,mode,region,width):
    """Project exact PTS IDs onto the validated section. No sorting/renumbering of rows."""
    original=np.asarray(part["id"]); ids=np.asarray(ids)
    if (original.ndim!=1 or original.dtype.kind not in "iu" or ids.ndim!=1 or not ids.size
            or ids.dtype.kind not in "iu" or ids.min()<1):
        raise ValueError("智能候选缺少有效的原始点号。")
    selected=np.isin(original,ids)
    # The validated snapshot supplies unique candidate IDs; each must survive.
    if int(np.count_nonzero(selected))!=ids.size:
        raise ValueError("候选点号与当前全密度区段不符，未接收任何点。")
    if mode=="example":
        from .viewer import _side_wall_mask
        visible=_side_wall_mask(part)
    else:
        visible=wall_mask(part,mode,region,width)
    if visible is not None and np.any(selected&~visible):
        raise ValueError("候选点超出当前壁带，未接收任何点。")
    return selected


class SamReceiver:
    def _show_sam_receiver(self):
        """The explicit return click asks to edit in this window; don't take keyboard focus."""
        try:
            if self.root.state() in ("iconic","withdrawn"):
                self.root.deiconify()
            self.root.lift()
        except TclError:
            pass

    def _sam_view_key(self):
        cloud=self.cloud
        if (cloud is None or cloud.is_preview or not getattr(cloud,"fingerprint","")
                or not self.current_interval):
            return None
        mode=self._active_side_mode()
        if mode=="overview":mode="section"
        box=None if mode=="example" else wall_bounds(mode,self.side_region,self._wall_width())
        return (str(self.source),cloud.fingerprint,tuple(self.current_interval),mode,box)

    def _ack_sam(self,status,message):
        t=self._sam_transfer
        # Even if the acknowledgement temporarily cannot be written, do not
        # apply this request a second time or hold up unrelated windows.
        self._sam_transfer=None
        if not hasattr(self,"_sam_ack_retries"):self._sam_ack_retries={}
        self._sam_ack_retries[t["channel"]]=(t["request"],status,message)
        self.state_var.set(message)
        self._try_sam_ack(t["channel"])

    def _try_sam_ack(self,channel):
        from . import sam_return
        request,status,message=self._sam_ack_retries[channel]
        try:
            sam_return.reply(channel,request,status,message)
        except sam_return.ReturnClosed:
            self.state_var.set(f"{message}  原回传窗口的通道已关闭。")
        except (OSError,ValueError,RuntimeError) as exc:
            self.state_var.set(f"{message}  回执暂未写入：{exc}")
            return False
        del self._sam_ack_retries[channel]
        return True

    def _return_origin(self,t):
        key=t["key"]
        return f"{Path(key[0]).name}，s {key[2][0]:.3f} 至 {key[2][1]:.3f}"

    def _sam_begin_return(self,key,path,channel,request):
        """The actual NPZ reads and many-to-many mapping never run on the Tk thread."""
        from . import sam_return
        self._sam_transfer=dict(key=key,path=path,channel=channel,request=request,stage="read")
        self._seq["sam_receive"]+=1
        self._workers["sam_receive"].put(("sam_receive",self._seq["sam_receive"]),
                                  lambda:sam_return.read_candidate(channel,request,path))

    def _sam_return_read(self,ids):
        t=self._sam_transfer
        key=t["key"];active=self._sam_view_key()
        if active is None or key[:2]!=active[:2]:
            raise ValueError("智能候选来自另一份或尚未就绪的点云。请先打开 "+self._return_origin(t)+" 后重新传回。")
        if getattr(self,"_picking_band",False) or getattr(self.editor,"drag",None) is not None:
            raise ValueError("主程序有未完成的拖框，请完成或取消后重新传回。")
        if not _same_roi(key,active):
            t["stage"]="confirm"
            self._show_sam_receiver()
            old_candidate=self.editor.candidate
            old_section=self.current_section
            msg="该窗口来自 "+self._return_origin(t)+"。是否回到它原来的区段和壁带，再接收候选？"
            if self.editor.n or self.editor.rects:
                msg+="\n返回会放弃当前位置的待确认选区。取消可保留现状，已确认的标签不受影响。"
            restore=messagebox.askyesno("返回智能点选所在位置？",msg,parent=self.root,default="no")
            if self._closed or getattr(self,"_sam_transfer",None) is not t:return
            if not restore:
                raise ValueError("已取消返回原区段，现有选区保持不变。可在试验窗口再次传回。")
            if (not _same_roi(active,self._sam_view_key()) or self.current_section is not old_section
                    or self.editor.candidate is not old_candidate):
                raise ValueError("确认期间主程序已切换位置，请重新传回。")
            if (not self.set_interval(*key[2],example=key[3]=="example",discard_accepted=True)
                    or key[3]!="example" and not self.set_side_mode(key[3],key[4] if key[3]=="custom" else None)):
                raise ValueError("未能返回原来的区段和壁带，请重新传回。")
            self.state_var.set("正在读取智能点选所在的原区段，加载后会显示黄色候选。")
        t.update(ids=ids,stage="waiting",epochs=(self._seq["open"],self._seq["section"]))
        self._advance_sam_return()

    def _advance_sam_return(self):
        t=self._sam_transfer
        if t["stage"]!="waiting":return
        if (t["epochs"]!=(self._seq["open"],self._seq["section"]) or
                not _same_roi(t["key"],self._sam_view_key()) or getattr(self,"_picking_band",False)):
            self._ack_sam("rejected","接收期间区段或壁带已变化。本次未接收，可在原位置重新传回。")
            return
        if self.editor.store is None:
            self._ack_sam("rejected","当前正式标注工程不可用，请检查工程状态后重试。");return
        if not self.editor._state_ready():
            section=getattr(self,"_failed_section",())
            cross=getattr(self,"_failed_full_cross",())
            if section and section[:2]==t["epochs"]:
                self._ack_sam("rejected","原区段未能读入。"+str(section[-1]))
            elif cross and cross[:3]==(*t["epochs"],self._seq["cross"]):
                self._ack_sam("rejected","原区段的全密度断面未能显示。"+str(cross[-1]))
            return
        selection=self._sam_selection()
        if selection is None:
            self._ack_sam("rejected","原区段尚未就绪或已变化，请重新传回。");return
        stamp,part,_,_,_,mode,_,region,width=selection
        ids=t.pop("ids")
        t.update(stage="mapping",stamp=stamp,part=part)
        self._workers["sam_receive"].put(("sam_receive",self._seq["sam_receive"]),
                lambda:map_candidate(part,ids,mode,region,width))

    def _sam_return_ready(self,payload,err):
        t=getattr(self,"_sam_transfer",None)
        if t is None or self._closed:return
        try:
            if err:raise ValueError(err)
            if t["stage"]=="read":
                self._sam_return_read(payload)
            elif t["stage"]=="mapping":
                def current():
                    sel=self._sam_selection()
                    return not self._closed and sel is not None and sel[0]==t["stamp"]
                if not current():
                    raise ValueError("核对期间已切换区段或壁带。未改动当前选区，请重新传回。")
                t["stage"]="install"
                self._show_sam_receiver()
                accepted=self.editor.receive_sam_mask(t["part"],payload,current)
                if self._closed or getattr(self,"_sam_transfer",None) is not t:return
                if not accepted:
                    raise ValueError("已保留主程序原有待选点。需要替换时可在试验窗口再次传回。")
                self._ack_sam("accepted",f"主程序已接收 {self.editor.n:,} 个黄色待选点。可手动增减、选择类别并确认保存。")
        except (OSError,ValueError,RuntimeError,MemoryError,TclError) as exc:
            if self._closed or getattr(self,"_sam_transfer",None) is not t:return
            self._ack_sam("rejected",str(exc) or "主程序内存不足，请缩小壁带后再试。")

    def _close_sam_channels(self):
        from . import sam_return
        for channel in getattr(self,"_sam_channels",{}).values():
            try:sam_return.close_channel(channel)
            except (OSError,ValueError,RuntimeError):pass
        self._sam_channels={}
        self._sam_ack_retries={}
        self._sam_transfer=None
