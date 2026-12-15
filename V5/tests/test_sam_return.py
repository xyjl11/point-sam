"""Tests for snapshot-bound return messages, ACKs and closed-window handling."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
from src import sam_bridge,sam_return as ipc


class ReturnChannelTest(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name)/"来源有 空格 & 中文"
        a=np.arange(5,dtype=np.float64)
        self.src=self.root/"original cloud.pts";self.sha="b1"*32
        self.ids=np.array([9002,6,1135,455,13],dtype=np.uint32)
        self.part=dict(x=a,y=a+1,z=a+2,s=a,u=a,h=a,id=self.ids,intensity=-a.astype(int))
        self.p=self.snapshot();self.m=sam_bridge.load_snapshot(self.p)[1]
        self.c=ipc.open_channel(self.p,self.sha)

    def snapshot(self):
        return sam_bridge.write_snapshot(self.part,None,source_path=self.src,
                 source_sha256=self.sha,interval=(0.,4.),mode="section",bounds=None,directory=self.root)

    def test_original_ids_messages_and_ack(self):
        req=ipc.send_candidate(self.c,self.m,self.ids[[3,0]])
        self.assertEqual(ipc.pending_request(self.c),req)
        self.assertIsNone(ipc.read_ack(self.c,req))
        with self.assertRaises(ValueError):ipc.send_candidate(self.c,self.m,[6])
        np.testing.assert_array_equal(ipc.read_candidate(self.c,req,self.p),[455,9002])
        ipc.reply(self.c,req,"accepted","已接收 2 点")
        self.assertIsNone(ipc.pending_request(self.c))
        self.assertFalse((self.c/f"request_{req}.npz").exists())
        # A repeated reply cannot change the outcome that the host already published.
        ipc.reply(self.c,req,"rejected","重复")
        self.assertEqual(ipc.read_ack(self.c,req)["message"],"已接收 2 点")
        other=ipc.send_candidate(self.c,self.m,[6])
        self.assertNotEqual(req,other)
        ipc.reply(self.c,other,"rejected","已保留现有选区。")
        self.assertEqual(ipc.read_ack(self.c,other)["status"],"rejected")

    def test_not_wrong_cloud_window_or_source_rows(self):
        p2=self.snapshot();c2=ipc.open_channel(p2,self.sha)
        for m in [dict(self.m,source_sha256="a2"*32),dict(self.m,snapshot_id="0"*32)]:
            with self.assertRaises(ValueError):ipc.send_candidate(self.c,m,[6])
        with self.assertRaises(ValueError):ipc.send_candidate(c2,self.m,[6])
        req=ipc.send_candidate(self.c,self.m,[6,77]) # 77 exists in neither snapshot
        with self.assertRaises(ValueError):ipc.read_candidate(self.c,req,self.p)
        with self.assertRaises(ValueError):ipc.read_candidate(self.c,req,p2)
        self.assertIsNone(ipc.pending_request(c2))
        for rid in ("..","bad",str(self.p)):
            with self.assertRaises(ValueError):ipc.read_candidate(self.c,rid,self.p)

    def test_invalid_results_leave_no_pending_request(self):
        for values in ([],[-1],[0],[6,6],[6.5],[2**33],[[6]],[1,2,3,4,5,6]):
            with self.assertRaises(ValueError):ipc.send_candidate(self.c,self.m,values)
        with patch.object(np,"savez",side_effect=OSError("full disk")),self.assertRaises(OSError):
            ipc.send_candidate(self.c,self.m,[6])
        self.assertIsNone(ipc.pending_request(self.c))
        self.assertFalse(list(self.c.glob("*.tmp")))

    def test_packet_from_another_channel_is_rejected(self):
        r=ipc.send_candidate(self.c,self.m,[1135,6])
        other=ipc.open_channel(self.p,self.sha)
        file=self.c/f"request_{r}.npz"
        (other/file.name).write_bytes(file.read_bytes())
        with self.assertRaises(ValueError):ipc.read_candidate(other,r,self.p)
        file.write_bytes(b"not a zip")
        with self.assertRaises(Exception):ipc.read_candidate(self.c,r,self.p)
        ipc.reply(self.c,r,"rejected","文件损坏，请重新发送")
        self.assertIsNone(ipc.pending_request(self.c))

    def test_close_and_release(self):
        first=ipc.send_candidate(self.c,self.m,[6]);ipc.reply(self.c,first,"accepted","已接收")
        second=ipc.send_candidate(self.c,self.m,[13])
        ipc.close_channel(self.c)
        self.assertEqual(ipc.read_ack(self.c,first)["status"],"accepted")
        with self.assertRaises(ipc.ReturnClosed):ipc.read_ack(self.c,second)
        with self.assertRaises(ipc.ReturnClosed):ipc.send_candidate(self.c,self.m,[6])
        self.assertFalse(ipc.is_open(self.c))
        ipc.release_channel(self.c)
        self.assertFalse(self.c.exists());self.assertTrue(self.p.is_file())
        with self.assertRaises(ipc.ReturnClosed):ipc.read_ack(self.c,first)

    def test_dead_host_never_receives(self):
        with patch.object(ipc,"_pid_alive",return_value=False):
            self.assertFalse(ipc.is_open(self.c))
            with self.assertRaises(ipc.ReturnClosed):ipc.send_candidate(self.c,self.m,[6])

    def test_partial_unpublished_and_forged_ack(self):
        (self.c/"stage_never_published.tmp").write_text("partial")
        self.assertIsNone(ipc.pending_request(self.c))
        req=ipc.send_candidate(self.c,self.m,[455])
        (self.c/f"ack_{req}.json").write_text(json.dumps(dict(request_id=req,token="other",status="accepted")))
        with self.assertRaises(ValueError):ipc.read_ack(self.c,req)

if __name__=="__main__":unittest.main()
