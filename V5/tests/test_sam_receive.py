import queue
import tempfile
import threading
from tkinter import TclError
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock,patch

import numpy as np
from src import sam_bridge,sam_return
from src.annotations import AnnotationStore
from src.editor_ui import Editor,CLASSES,OPS,TOOLS
from src.sam_receive_ui import map_candidate
from src.viewer import Viewer


class Var:
    def __init__(self,value=None):self.value=value
    def set(self,value):self.value=value
    def get(self):return self.value


class ReceiveTest(unittest.TestCase):
    def setUp(self):
        tmp=tempfile.TemporaryDirectory();self.addCleanup(tmp.cleanup);self.folder=Path(tmp.name)
        v=self.v=Viewer.__new__(Viewer)
        v.cloud=SimpleNamespace(is_preview=False,fingerprint="e"*64,alignment={"quality":{"median_section_width":4.}})
        v._closed=False;v.source=self.folder/"same.pts";v.root=Mock();v.state_var=Var()
        v._seq=dict(open=2,section=4,cross=6,sam_receive=0);v._workers={"sam_receive":Mock()}
        v._events=queue.Queue();v.current_interval=(7.,7.2);v.side_mode="custom"
        v.side_region=(1.,2.,-.3,.3);v._example=False;v.cross_detail="full"
        v._canvas={};v._base={"side":None};v._bound={"side":None}
        v._schedule=Mock();v._side_camera=None
        part=dict(id=np.array([33,29,82,12,58],np.uint32),s=np.array([7,7.08,7.12,7.14,7.2]),
                  u=np.array([1.,1.3,1.5,2.,-1.5]),h=np.array([0.,.04,.08,.12,.04]),
                  x=np.arange(5.),y=np.arange(5.)+2,z=np.arange(5.)+3,
                  intensity=np.arange(5,dtype=np.int32))
        self.part=v.current_section=part
        e=v.editor=Editor.__new__(Editor)
        e.v=v;e.root=self.folder;e.store=AnnotationStore(self.folder,v.cloud.fingerprint,100)
        e.part=part;e.mode="browse";e.store_error="";e.paint_bounds={}
        e.candidate=e.labels=e.drag=None;e.history=[];e.rects={};e.n=0
        e.op_var=Var(OPS["subtract"]);e.category_var=Var(CLASSES[2]);e.hint=Var();e.stats=Var()
        e.mode_var=Var(TOOLS["browse"])
        e.commit_button=e.clear_button=e.undo_button=e.save_button=Mock()
        e.sync_hints=Mock()  # Rendering is covered by the separate real Tk acceptance.
        self.key=v._sam_selection()[0][-1]
        snap=self.path=sam_bridge.write_snapshot(part,np.array([1,1,1,1,0],bool),
             source_path=v.source,source_sha256=v.cloud.fingerprint,interval=v.current_interval,
             mode=v.side_mode,bounds=v.side_region,directory=self.folder)
        _,self.meta=sam_bridge.load_snapshot(snap)
        self.channel=sam_return.open_channel(snap,v.cloud.fingerprint)
        self.proc=Mock();self.proc.poll.return_value=None
        v._sam_windows={self.key:(self.proc,snap)};v._sam_channels={snap:self.channel}

    def publish(self,*ids):
        return sam_return.send_candidate(self.channel,self.meta,np.array(ids,dtype=np.uint32))

    def work(self):
        v=self.v
        _,fn=v._workers["sam_receive"].put.call_args.args
        try:result,err=fn(),None
        except Exception as ex:result,err=None,str(ex)
        v._sam_return_ready(result,err)

    def test_normal_return_refine_choose_class_commit_save_reopen_and_undo(self):
        v=self.v;e=v.editor
        v.root.state.return_value="iconic"
        r=self.publish(82,33)
        v._poll_sam_windows(force=True);self.work();self.work()
        self.assertEqual(sam_return.read_ack(self.channel,r)["status"],"accepted")
        v.root.deiconify.assert_called_once();v.root.lift.assert_called_once()
        v.root.focus_force.assert_not_called()
        np.testing.assert_array_equal(e.candidate,[1,0,1,0,0])
        self.assertEqual((e.mode,e.operation(),e.class_id(),e.n),("box","add",2,2))
        self.assertFalse(e.store.dirty)
        self.assertFalse(e.store.path.exists())
        e.accept_mask(np.array([0,1,0,0,0],bool))
        e.set_op("subtract");e.accept_mask(np.array([1,0,0,0,0],bool))
        e.set_class(3);self.assertTrue(e.commit());self.assertTrue(e.save())
        reopened=AnnotationStore(self.folder,self.key[1],100)
        np.testing.assert_array_equal(reopened.get(self.part["id"]),[0,3,3,0,0])
        self.assertTrue(e.undo());np.testing.assert_array_equal(e.store.get(self.part["id"]),0)

    def test_existing_selection_cancellable_and_accepted_replacement_undo(self):
        v=self.v;e=v.editor;e.mode="box";e.mode_var.set(TOOLS["box"])
        old=np.array([0,1,0,0,0],bool)
        e.candidate=old;e.n=1;e.rects={"side":(1.,2.,0.,1.)}
        for accept in (False,True):
            r=self.publish(82,33);v._poll_sam_windows(force=True);self.work()
            with patch("src.editor_ui.messagebox.askyesno",return_value=accept) as ask:
                self.work();ask.assert_called_once()
            self.assertEqual(sam_return.read_ack(self.channel,r)["status"],"accepted" if accept else "rejected")
            if not accept:self.assertIs(e.candidate,old);self.assertTrue(e.rects)
        self.assertTrue(e.undo());self.assertIs(e.candidate,old)
        self.assertFalse(e.store.dirty)

    def test_cross_file_and_navigation_during_mapping_rejected(self):
        v=self.v
        r=self.publish(33);v._poll_sam_windows(force=True)
        v.source=self.folder/"other.pts";self.work()
        self.assertEqual(sam_return.read_ack(self.channel,r)["status"],"rejected")
        self.assertIsNone(v.editor.candidate)
        v.source=self.folder/"same.pts"
        r=self.publish(33);v._poll_sam_windows(force=True);self.work()
        v._seq["section"]+=1;self.work()
        self.assertEqual(sam_return.read_ack(self.channel,r)["status"],"rejected")
        self.assertIsNone(v.editor.candidate)

    def test_other_wall_decline_then_restore_after_consent(self):
        v=self.v
        v.side_mode="right";v.side_region=None;v.current_interval=(8.,9.)
        r=self.publish(82);v._poll_sam_windows(force=True)
        with patch("src.sam_receive_ui.messagebox.askyesno",return_value=False):
            self.work()
        self.assertEqual((v.current_interval,v.side_mode),((8.,9.),"right"))
        self.assertEqual(sam_return.read_ack(self.channel,r)["status"],"rejected")
        def switch(a,b,**opts):
            self.assertTrue(opts["discard_accepted"])
            v._seq["section"]+=1;v.current_interval=(a,b);v.current_section=None
            v.cross_detail="awaiting";return True
        def wall(mode,region):v.side_mode,v.side_region=mode,region;return True
        v.set_interval=Mock(side_effect=switch);v.set_side_mode=Mock(side_effect=wall)
        v.last_error="过期的侧视渲染错误"
        v._failed_section=(2,4,"过期的区段载入错误")
        v._failed_full_cross=(2,4,6,"过期的断面渲染错误")
        r=self.publish(82);v._poll_sam_windows(force=True)
        with patch("src.sam_receive_ui.messagebox.askyesno",return_value=True):
            self.work()
        self.assertIsNone(sam_return.read_ack(self.channel,r))
        v.current_section=v.editor.part=self.part;v.cross_detail="full"
        v._poll_sam_windows(force=True);self.work()
        self.assertEqual(sam_return.read_ack(self.channel,r)["status"],"accepted")
        np.testing.assert_array_equal(v.editor.candidate,[0,0,1,0,0])

    def test_only_errors_for_current_section_or_full_cross_reject_a_waiting_return(self):
        v=self.v
        for source in ("section","cross"):
            r=self.publish(33);v._poll_sam_windows(force=True)
            v.cross_detail="awaiting"
            v._failed_section=(1,4,"old");v._failed_full_cross=(2,4,5,"old")
            self.work()
            self.assertIsNone(sam_return.read_ack(self.channel,r))
            if source=="section":v._failed_section=(2,4,"current read")
            else:v._failed_full_cross=(2,4,6,"current render")
            v._poll_sam_windows(force=True)
            ack=sam_return.read_ack(self.channel,r)
            self.assertEqual(ack["status"],"rejected");self.assertIn("current",ack["message"])

    def test_request_processed_even_if_child_exited_before_poll(self):
        r=self.publish(33)
        self.proc.poll.return_value=0
        self.v._poll_sam_windows(force=True);self.work();self.work()
        self.assertEqual(sam_return.read_ack(self.channel,r)["status"],"accepted")
        self.v._poll_sam_windows(force=True)
        self.assertFalse(self.channel.exists())
        self.assertEqual(self.v.editor.n,1)

    def test_no_apply_twice_on_ack_io_error(self):
        v=self.v;r=self.publish(29);v._poll_sam_windows(force=True);self.work()
        with patch.object(sam_return,"reply",side_effect=OSError("briefly held")):
            self.work()
            self.assertIsNone(v._sam_transfer)  # another live channel may receive independently
            self.assertIn(self.channel,v._sam_ack_retries)
        self.assertTrue(v.editor.undo());self.assertIsNone(v.editor.candidate)
        v._poll_sam_windows(force=True)
        self.assertEqual(sam_return.read_ack(self.channel,r)["status"],"accepted")
        self.assertIsNone(v.editor.candidate)

    def test_mapping_rejects_out_of_wall_and_missing_ids(self):
        for ids in ([33,1],[33,58],[33,33],[]):
            with self.subTest(ids=ids),self.assertRaises(ValueError):
                map_candidate(self.part,np.array(ids,dtype=np.uint32),"custom",self.v.side_region,4.)

    def test_load_during_read_replies_and_next_request_can_run(self):
        v=self.v;r=self.publish(29);v._poll_sam_windows(force=True)
        tag,job=v._workers["sam_receive"].put.call_args.args
        # Exercise the actual Viewer.load sequence invalidation and Tk event dispatch.
        oldcloud=v.cloud
        for name in ("side_hint","frame_var","example_button","direction_button","src_var","range_var","count_var"):
            setattr(v,name,Mock())
        v.sync_side_hints=Mock();v.progress={};v._cancel_open=threading.Event()
        v._workers["open"]=Mock()
        v.load(self.folder/"different.pts")
        v._events.put((tag,job(),None));v._poll()
        self.assertEqual(sam_return.read_ack(self.channel,r)["status"],"rejected")
        self.assertIsNone(v._sam_transfer)
        v.source=self.folder/"same.pts";v.cloud=oldcloud;v.current_interval=self.key[2]
        v.side_mode=self.key[3];v.side_region=self.key[4];v.current_section=v.editor.part=self.part
        v.cross_detail="full";v.editor.store=AnnotationStore(self.folder,self.key[1],100)
        r=self.publish(29);v._poll_sam_windows(force=True);self.work();self.work()
        self.assertEqual(sam_return.read_ack(self.channel,r)["status"],"accepted")

    def test_closing_during_restore_dialog_never_touches_destroyed_host(self):
        v=self.v;v.side_mode="left";v.side_region=None
        r=self.publish(29);v._poll_sam_windows(force=True)
        def close_in_prompt(*args,**kwargs):
            v._closed=True;v._close_sam_channels()
            raise TclError("application has been destroyed")
        with patch('src.sam_receive_ui.messagebox.askyesno',side_effect=close_in_prompt):
            self.work()
        with self.assertRaises(sam_return.ReturnClosed):sam_return.read_ack(self.channel,r)
        self.assertIsNone(v.editor.candidate)

    def test_full_interval_from_overview_and_preexisting_labels_until_explicit_commit(self):
        v=self.v;e=v.editor
        v.side_mode="overview";v.side_region=None
        self.key=v._sam_selection()[0][-1];self.assertEqual(self.key[3],"section")
        self.path=sam_bridge.write_snapshot(self.part,None,source_path=v.source,
                       source_sha256=v.cloud.fingerprint,interval=v.current_interval,
                       mode="section",bounds=None,directory=self.folder)
        _,self.meta=sam_bridge.load_snapshot(self.path)
        self.channel=sam_return.open_channel(self.path,v.cloud.fingerprint)
        v._sam_windows={self.key:(self.proc,self.path)};v._sam_channels={self.path:self.channel}
        e.store.assign([29,58],2);e.store.save(v.current_interval);e._read_labels()
        previous=e.store.path.read_bytes()
        r=self.publish(29);v._poll_sam_windows(force=True);self.work();self.work()
        self.assertEqual(sam_return.read_ack(self.channel,r)["status"],"accepted")
        self.assertEqual(e.mode,"box");self.assertEqual(v._active_side_mode(),"section")
        self.assertEqual(e.store.path.read_bytes(),previous);self.assertFalse(e.store.dirty)
        e.set_class(1);self.assertFalse(e.commit())
        np.testing.assert_array_equal(e.store.get([29,58]),[2,2])
        with patch("src.editor_ui.messagebox.askyesno",return_value=True) as ask:
            self.assertTrue(e.commit(overwrite=True))
            ask.assert_called_once()
        np.testing.assert_array_equal(e.store.get([29,58]),[1,2])
        self.assertEqual(e.store.path.read_bytes(),previous)

if __name__=="__main__":unittest.main()
