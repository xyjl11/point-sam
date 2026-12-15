import csv
import hashlib
import json
import queue
import tempfile
import threading
import time
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch
from pathlib import Path
import numpy as np
from interactive_trial import (CUSTOM_LABEL, MEMORY_HINT, Engine, Trial, TrialStartupError,
                               features, hit, paint_overlay, project_raster, publish_and_wait,
                               save_result, snapshot_caption)

class Fake:
    def __init__(self):
        self.calls=[];self.encoded=0
    def encode(self,xyz,feat):self.n=len(xyz);self.encoded+=1
    def predict(self,indices,labels,prev_logits=None):
        self.calls.append((tuple(indices),tuple(labels),prev_logits is not None))
        logits=np.zeros(self.n) if prev_logits is None else prev_logits.copy()
        logits[indices[-1]]=1 if labels[-1] else -1
        return {"logits":logits}

class Cases(unittest.TestCase):
    def test_hit(self):
        xy=np.array([[10,10],[10,10],[33,12],[100,200]])
        self.assertEqual(hit(xy,10,10).tolist(),[0,1])
        other=np.array([[100,100],[40,40],[40,40],[11,12]])
        self.assertEqual(hit(other,40,41,[0,1]).tolist(),[1])
        self.assertFalse(len(hit(xy,51,69)))
    def test_features(self):
        raw=np.arange(-20,21);f=features(raw,"scalar")
        self.assertEqual(f.shape,(len(raw),3))
        self.assertAlmostEqual(f[0,0],0);self.assertAlmostEqual(f[-1,-1],1)
        self.assertTrue(np.allclose(features(raw,"constant"),128/255))
    def test_cached_raster_and_pick_preserve_pixels_and_ties_when_zoomed(self):
        rng=np.random.default_rng(321)
        p=np.vstack(([[3.,4.],[3.,4.],[2.75,4.]],rng.normal(loc=[3,4],size=(5000,2))))
        mask=rng.random(len(p))<.2;pool=np.array([4,0,1,39,77,13])
        for co,sc in [(np.array([3,4]),.012),(np.array([2.1,3.2]),.037)]:
            w,h=113,91;xy,linear,base=project_raster(p,co,sc,w,h)
            prev=(p-co)*[1/sc,-1/sc]+[(w-1)/2,(h-1)/2];pix=np.rint(prev).astype(int)
            vis=(pix[:,0]>=0)&(pix[:,0]<w)&(pix[:,1]>=0)&(pix[:,1]<h)
            old=np.empty((h,w,3),np.uint8);old[:]=[16,31,40]
            for m,c in [(vis,[174,205,212]),(vis&mask,[255,201,37]),(pool[vis[pool]],[229,115,226])]:
                idx=pix[m];old[idx[:,1],idx[:,0]]=c
            out=base.copy();paint_overlay(out,linear,mask,[255,201,37]);paint_overlay(out,linear,pool,[229,115,226])
            np.testing.assert_array_equal(out,old);np.testing.assert_array_equal(xy,prev)
            for at in [(0,0),tuple(xy[0]),(w-1,h-1)]:
                for group in [None,np.arange(len(p)-1,-1,-1)]:
                    rows=np.arange(len(p)) if group is None else group
                    dist=np.sum((prev[rows]-at)**2,axis=1);ii=np.flatnonzero(dist<=64)
                    np.testing.assert_array_equal(hit(xy,*at,rows=group),rows[ii[np.argsort(dist[ii],kind="stable")]])
    def test_saves_original_ids_and_identity(self):
        with tempfile.TemporaryDirectory() as d:
            a=save_result(d,"a","scalar","abc",[7000,2])
            b=save_result(d,"a","scalar","abc",[7000])
            self.assertNotEqual(a,b)
            with a.open(encoding="utf-8-sig") as f:rows=list(csv.DictReader(f))
            self.assertEqual([int(r["point_id"]) for r in rows],[7000,2])
            self.assertTrue(all(r["source_sha256"]=="abc" and r["status"]=="model_candidate" for r in rows))
    def test_model_reuses_prefix_and_replays_after_undo(self):
        f=Fake();w=Engine("cpu",lambda:f);d={k:np.arange(6) for k in ("x","y","z","source_value")}
        def run(clicks):
            seq=w.request(("case","constant"),d,clicks)
            s,ok,m=w.results.get(timeout=4);self.assertEqual((s,ok),(seq,"ok"));return m
        try:
            self.assertIsNone(run([]));self.assertTrue(run([(4,1)])[4])
            self.assertFalse(run([(4,1),(1,0)])[1]);self.assertEqual(f.encoded,1)
            self.assertEqual(f.calls[-1],((4,1),(1,0),True))
            self.assertEqual(np.flatnonzero(run([(4,1)])).tolist(),[4]);self.assertEqual(len(f.calls),2)
            self.assertTrue(run([(4,1),(2,1)])[2])
        finally:w.stop();w.thread.join(5)
    def test_drops_result_from_superseded_sample(self):
        started=threading.Event();release=threading.Event()
        class Slow(Fake):
            def encode(self,a,b):
                started.set();release.wait(3);super().encode(a,b)
        w=Engine("cpu",Slow);d={k:np.arange(8) for k in ("x","y","z","source_value")}
        try:
            w.request(("a","constant"),d,[(4,1)]);self.assertTrue(started.wait(3))
            seq=w.request(("b","scalar"),d,[(2,1)]);release.set()
            ans=w.results.get(timeout=5);self.assertEqual(ans[0],seq);self.assertEqual(np.flatnonzero(ans[2]).tolist(),[2])
            self.assertTrue(w.results.empty())
        finally:release.set();w.stop();w.thread.join(5)


class Cell:
    def __init__(self,x=None):self.x=x
    def set(self,x):self.x=x
    def get(self):return self.x


class SnapshotCases(unittest.TestCase):
    """Use the real Trial load/export methods without opening a desktop window."""
    def setUp(self):
        self.case_id="1"*32
        self.data={k:np.arange(5,dtype=np.float64) for k in ("x","y","z","s","u","h","source_value")}
        self.data.update(point_id=np.array([31,21,20,44,55],dtype=np.uint32),source_sha256=np.array("a"*64))
        self.meta=dict(schema_version=1,snapshot_id=self.case_id,source_name="隧道.pts",
                       source_path="E:/采集/隧道.pts",source_sha256="a"*64,s_range=[3.0,8.75],
                       wall_mode="right",wall_bounds=[None,-2.123456,None,None],point_count=5)
        a=Trial.__new__(Trial);self.a=a
        a.input_path=Path("外部壁带.npz");a.snapshot=None
        a.mode=Cell("统一灰色");a.case=Cell(CUSTOM_LABEL);a.source_text=Cell();a.status=Cell();a.xy={}
        a.save_btn=SimpleNamespace(state=lambda flags:None)
        a.cv={k:SimpleNamespace(delete=lambda *args:None) for k in ("side","cross")}
        a.seq=0;a.engine=None;a.raster={};a.bounds={};a.img={};a._closed=False
        a.return_dir=None;a.return_btn=Mock();a.return_status=Cell()
        a._return_events=queue.SimpleQueue();a._return_stop=threading.Event()
        a._return_pending=None;a._return_closed=False;a._return_accepted=None
        a._return_version=0;a._return_painted=None;a._candidate_count=0
        a.session_kind="unit_test";a.fit=lambda:None;a.forget=lambda:None;a.request=lambda:None
    def test_dynamic_load_mode_reset_and_identity(self):
        a=self.a
        with patch("interactive_trial.load_snapshot",return_value=(self.data,self.meta)) as reader:
            a.load();reader.assert_called_once_with(a.input_path)
            self.assertEqual(a.key,("view_"+self.case_id,"constant"))
            self.assertIn("隧道.pts",a.source_text.get())
            self.assertIn("右壁",a.source_text.get())
            self.assertIn("3.0000 至 8.7500",a.source_text.get())
            self.assertIn("不限 至 -2.1235",a.source_text.get())
            first_d=a.d
            a.clicks=[(1,1)];a.mask=np.ones(5,dtype=bool)
            a.mode.set("第四列灰度");a.load()
            self.assertIs(first_d,a.d);self.assertEqual(reader.call_count,1)
            self.assertEqual(a.key,("view_"+self.case_id,"scalar"))
            self.assertEqual(a.clicks,[]);self.assertIsNone(a.mask)
        with tempfile.TemporaryDirectory() as d:
            a.output=Path(d);a.clicks=[(1,1),(3,0)];a.mask=np.array([True,True,False,False,False])
            a.save()
            path,=a.output.glob("*.csv")
            with path.open(encoding="utf-8-sig",newline="") as fp:rows=list(csv.DictReader(fp))
            self.assertEqual([int(row["point_id"]) for row in rows],[31,21])
            self.assertTrue(all(row["trial_case"]==a.key[0] and row["source_sha256"]=="a"*64
                                and row["status"]=="model_candidate" for row in rows))
            log=json.loads(path.with_suffix(".json").read_text("utf-8"))
            self.assertEqual(log["snapshot"],self.meta)
            self.assertEqual(log["prompts"],[{"point_id":21,"positive":True},{"point_id":44,"positive":False}])
    def test_bad_snapshot_does_not_load_demo_or_submit_any_request(self):
        a=self.a;called=[]
        a.request=lambda:called.append(True)
        with patch("interactive_trial.load_snapshot",side_effect=ValueError("错误的来源指纹")),patch("interactive_trial.paths") as fixed:
            a.load()
            fixed.assert_not_called()
        self.assertIn("错误的来源指纹",a.status.get())
        self.assertEqual(a.pts,{})
        self.assertFalse(called or hasattr(a,"d"))
    def test_section_caption_without_bounds(self):
        self.assertIn("全断面",snapshot_caption(dict(self.meta,wall_mode="section",wall_bounds=None)))
    def test_initial_memory_failure_exits_without_starting_model_thread(self):
        a=self.a
        with patch("interactive_trial.load_snapshot",side_effect=MemoryError()),patch("interactive_trial.Engine") as create:
            with self.assertRaisesRegex(TrialStartupError,"缩短区段"):a._start()
            create.assert_not_called()
        self.assertIn(MEMORY_HINT,a.status.get())
        self.assertIsNone(a.mask)
        self.assertFalse(hasattr(a,"d"))
    def test_unexpected_startup_failure_stops_existing_non_daemon_worker(self):
        a=self.a;w=Engine("cpu",Fake)
        a.engine=w;a.load=lambda:True
        a.poll=lambda:(_ for _ in ()).throw(RuntimeError("注入初始化失败"))
        try:
            with self.assertRaisesRegex(RuntimeError,"注入"):a._start()
            w.thread.join(2);self.assertFalse(w.thread.is_alive())
        finally:w.stop();w.thread.join(2)

    def test_render_memory_failure_invalidates_old_mask_and_pending_paint(self):
        a=self.a;a.d=self.data;a.key=("view_"+self.case_id,"constant")
        a.snapshot=(self.data,self.meta);a.seq=72;a.mask=np.ones(5,dtype=bool)
        a.display_seq=72;a.clicks=[(0,1)];a.started=0
        a.raster["side"]="old pixels";a.xy["side"]="old xy";a.pts={"side":"old data"}
        a._draw_views=lambda:(_ for _ in ()).throw(MemoryError())
        flags=[];a.save_btn=SimpleNamespace(state=flags.append)
        old_thread=Engine("cpu",Fake);a.engine=old_thread
        try:
            a.draw();old_thread.thread.join(2);self.assertFalse(old_thread.thread.is_alive())
            self.assertIn(MEMORY_HINT,a.status.get())
            self.assertIsNone(a.mask);self.assertIsNone(a.snapshot);self.assertFalse(hasattr(a,"d"))
            self.assertFalse(a.pts or a.xy or a.raster or a.clicks)
            a.painted(72)
            with patch("interactive_trial.save_result") as writer:a.save();writer.assert_not_called()
            self.assertEqual(flags,[["disabled"]])
        finally:old_thread.stop();old_thread.thread.join(2)
    def test_inference_worker_reports_memory_error_without_exception_message(self):
        class NoMemory:
            def encode(self,coords,feat):raise MemoryError()
        w=Engine("cpu",NoMemory)
        try:
            idx=w.request(("a","constant"),self.data,[])
            q=w.results.get(timeout=2);self.assertEqual(q[:2],(idx,"oom"))
        finally:w.stop();w.thread.join(2)


class ReturnCases(unittest.TestCase):
    def setUp(self):
        a=self.a=Trial.__new__(Trial)
        a.return_btn=Mock();a.save_btn=Mock();a.return_status=Cell()
        a.snapshot=(None,{"snapshot_id":"3"*32});a.return_dir=Path("test channel")
        a.mask=np.array([True,False,True,False]);a.d={"point_id":np.array([93,4,59,7],np.uint32)}
        a._return_events=queue.SimpleQueue();a._return_stop=threading.Event()
        a._return_pending=None;a._return_closed=False;a._return_accepted=None
        a._return_version=5;a._return_painted=None;a._candidate_count=2
        a._closed=False;a._pending_event=None;a.display_seq=a.seq=9
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        a.output = Path(tmp.name)
        a.key = ("view_3", "scalar")
        a.input_path = a.output / "sample.npz"
        a.engine = SimpleNamespace(runtime={"device":"cuda:0","checkpoint_sha256":"d"*64})
        a.started = a.opened_at = time.perf_counter()
        a.clicks = [(0,1),(1,0)]
        a.events = [{"action":"positive"}]
        a.undo_count = 0

    def test_replayable_return_trace_and_receipt(self):
        a=self.a
        a.painted(9)
        with patch("interactive_trial.threading.Thread") as ctor:
            self.assertTrue(a.return_candidate())
            call=ctor.call_args.kwargs
        a.clicks.clear()
        a.events[0]["action"]="changed"
        transport=Mock(ReturnClosed=FileNotFoundError)
        transport.send_candidate.return_value="request1"
        transport.read_ack.return_value={"status":"accepted","message":"ok"}
        call["target"](*call["args"],transport=transport,**call["kwargs"])
        path,=(a.output/"returns").glob("*.npz")
        with np.load(path,allow_pickle=False) as fp:
            np.testing.assert_array_equal(fp["point_id"],[93,4,59,7])
            np.testing.assert_array_equal(fp["selected_ids"],[93,59])
            record=json.loads(str(fp["meta_json"]))
            self.assertEqual(record["order_sha256"],hashlib.sha256(fp["point_id"]).hexdigest())
            self.assertEqual(record["feature_mode"],"scalar")
            self.assertEqual(record["runtime"]["device"],"cuda:0")
            self.assertEqual(record["events"],[{"action":"positive"}])
            self.assertEqual(record["prompts"],[{"point_id":93,"positive":True},{"point_id":4,"positive":False}])
        ack=json.loads(path.with_suffix(".json").read_text("utf-8"))
        self.assertEqual(ack["status"],"accepted")
        self.assertEqual(ack["request_id"],"request1")

    def test_failed_trace_write_does_not_send_unlogged_candidate(self):
        a=self.a
        transport=Mock(ReturnClosed=FileNotFoundError)
        with patch("interactive_trial.np.savez_compressed",side_effect=OSError("disk full")):
            publish_and_wait(a.return_dir,a.snapshot[1],a.d["point_id"],a.mask,5,
                             a._return_events,a._return_stop,transport,audit=(a.output,{}))
        self.assertEqual(a._return_events.get_nowait(),(5,"error","disk full"))
        self.assertFalse(any(a.output.iterdir()))
        transport.send_candidate.assert_not_called()

    def test_only_the_latest_painted_nonempty_in_a_live_window_can_return(self):
        a=self.a
        self.assertFalse(a.return_candidate())
        a.painted(8);self.assertFalse(a._can_return())
        a.painted(9);self.assertTrue(a._can_return())
        a._candidate_count=0;self.assertFalse(a.return_candidate())
        a._candidate_count=2;a.return_dir=None;self.assertFalse(a.return_candidate())
        a._invalidate_return();self.assertFalse(a._can_return())

    def test_pending_is_single_and_success_only_after_matching_ack(self):
        a=self.a;a.painted(9)
        with patch("interactive_trial.threading.Thread") as constructor:
            self.assertTrue(a.return_candidate());self.assertFalse(a.return_candidate())
            constructor.return_value.start.assert_called_once()
            args=constructor.call_args.kwargs["args"]
            self.assertIs(args[2],a.d["point_id"]);self.assertIs(args[3],a.mask)
        a._return_events.put((4,"accepted","旧回执"));a._poll_return()
        self.assertEqual(a._return_pending,5);self.assertNotIn("已传回",a.return_status.get())
        a._return_events.put((5,"waiting",""));a._poll_return()
        self.assertIsNone(a._return_accepted);self.assertNotIn("已传回",a.return_status.get())
        a._return_events.put((5,"accepted","可加减点"));a._poll_return()
        self.assertIsNone(a._return_pending);self.assertTrue(a._can_return())
        self.assertIn("已传回主程序",a.return_status.get())
        a.return_btn.configure.assert_called_with(text="再次传回")
        a._invalidate_return();self.assertFalse(a._can_return())
        self.assertIn("新候选需重新点击传回",a.return_status.get())

    def test_previous_revision_ack_and_rejection_and_closed(self):
        a=self.a;a._return_pending=4
        a._return_events.put((4,"accepted","主窗待确认"));a._poll_return()
        self.assertIn("新的结果尚未传回",a.return_status.get());a.painted(9)
        a._return_pending=5;a._return_events.put((5,"rejected","请选择原区段"));a._poll_return()
        self.assertTrue(a._can_return());self.assertIn("请选择原区段",a.return_status.get())
        a._return_pending=5;a._return_events.put((5,"closed",""));a._poll_return()
        self.assertFalse(a._can_return());self.assertIn("保存候选 CSV",a.return_status.get())
        self.assertTrue(np.array_equal(a.mask,[True,False,True,False]))

    def test_worker_uses_original_ids_and_waits_for_host(self):
        a=self.a
        transport=Mock(ReturnClosed=FileNotFoundError)
        transport.send_candidate.return_value="id"
        transport.read_ack.return_value={"status":"accepted","message":"到达主窗"}
        publish_and_wait(a.return_dir,a.snapshot[1],a.d["point_id"],a.mask,5,
                         a._return_events,a._return_stop,transport)
        ids=transport.send_candidate.call_args.args[2]
        np.testing.assert_array_equal(ids,[93,59]);transport.read_ack.assert_called_with(a.return_dir,"id")
        self.assertEqual(a._return_events.get_nowait(),(5,"waiting",""))
        self.assertEqual(a._return_events.get_nowait(),(5,"accepted","到达主窗"))

    def test_closed_connection_during_publish_never_claims_success(self):
        a=self.a;transport=Mock(ReturnClosed=FileNotFoundError)
        transport.send_candidate.side_effect=FileNotFoundError("会话已关闭")
        publish_and_wait(a.return_dir,a.snapshot[1],a.d["point_id"],a.mask,5,
                         a._return_events,a._return_stop,transport)
        transport.read_ack.assert_not_called()
        self.assertEqual(a._return_events.get_nowait(),(5,"closed","会话已关闭"))

    def test_real_channel_reply_or_owner_close_and_child_exit(self):
        from src import sam_return
        a=self.a
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)/("roi_"+"3"*32+".npz");p.touch()
            sha="a"*64;meta={"source_sha256":sha,"snapshot_id":"3"*32,"point_count":4}
            for action in ("ack","parent_close","child_close"):
                channel=sam_return.open_channel(p,sha)
                ev=queue.SimpleQueue();stop=threading.Event()
                w=threading.Thread(target=publish_and_wait,args=(
                    channel,meta,a.d["point_id"],a.mask,5,ev,stop))
                w.start()
                try:
                    self.assertEqual(ev.get(timeout=4)[:2],(5,"waiting"))
                    rid=sam_return.pending_request(channel);self.assertIsNotNone(rid)
                    if action=="ack":
                        sam_return.reply(channel,rid,"accepted","等候人工赋类")
                        self.assertEqual(ev.get(timeout=4),(5,"accepted","等候人工赋类"))
                    elif action=="parent_close":
                        sam_return.close_channel(channel)
                        self.assertEqual(ev.get(timeout=4)[:2],(5,"closed"))
                    else:stop.set()
                    w.join(3);self.assertFalse(w.is_alive())
                finally:
                    stop.set();w.join(3);sam_return.release_channel(channel)

if __name__=="__main__":unittest.main()
