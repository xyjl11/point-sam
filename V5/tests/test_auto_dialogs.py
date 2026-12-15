"""Headless tests for the queue and denoise controls."""
from pathlib import Path
import unittest
from unittest.mock import Mock, patch

from src.auto_dialogs import AutoDialogs, _action, _STATES
from src.auto_jobs import NAMES


class Value:
    def __init__(self, value):
        self.value = value

    def get(self):
        return self.value

    def set(self, value):
        self.value = value


class Queue(unittest.TestCase):
    def setUp(self):
        a = self.a = AutoDialogs()
        a.paths = [Path("batch")]
        a.folder = a.data = a.active = None
        a.v, a.e, a.w, a.store, a.panel = Mock(), Mock(), Mock(), Mock(), Mock()
        a.store.book = {}
        a.choose = Mock()
        a.choose.current.return_value = 0
        a.queue_pending, a.queue_kind = Value(True), Value("全部类别")
        a.queue_count, a.queue_hint, a.info = Value(""), Value(""), Value("")
        a._queue_state = "待核对"
        a._queue_tabs = {name: Mock() for name in _STATES}
        a._queue_load, a._queue_empty, a._queue_tip, a.bulk = Mock(), Mock(), Mock(), Mock()
        a._free, a._leave, a._go, a._read = Mock(), Mock(return_value=True), Mock(), Mock()
        a._fresh = Mock(return_value=[1])
        a._read.side_effect = lambda path: setattr(a, "review_kind", None)
        scope = dict(interval=(1.1, 1.5), mode="left", box=[-1, 1])
        self.rows = [dict(index=i, category=k, scope=scope, details={"target_points": 100},
                          count=0 if i==2 else 15) for i,k in enumerate((1, 2, 5, 4, 3))]
        a.preview = dict(id="batch", rows=self.rows, categories=[1, 2, 3, 4, 5],
                         hidden_sha256="", filter=None)
        a._state = lambda r: ("待核对", "已跳过", "未检出", "待复核", "待核对")[r["index"]]
        a.tree = Mock()
        a.tree.get_children.return_value = ()
        a.tree.selection.return_value = ()
        a.tree.selection_set.side_effect = self.select
        read = patch("src.auto_dialogs.read_batch", return_value=a.preview)
        read.start()
        self.addCleanup(read.stop)

    def select(self, key):
        self.a.tree.selection.return_value = (key,)

    def visible(self):
        insert = self.a.tree.insert
        ids = [c.kwargs["iid"] for c in insert.call_args_list]
        insert.reset_mock()
        return ids

    def test_queue_defaults_and_filters_keep_original_indices(self):
        a = self.a
        a._list()
        self.assertEqual(self.visible(), ["0", "4"])
        a.queue_kind.set(NAMES[3])
        a._list()
        self.assertEqual(self.visible(), ["4"])
        a.queue_kind.set("全部类别")
        for index, state in enumerate(("已跳过", "未检出", "已处理"), start=1):
            a._select_state(state)
            self.assertEqual(self.visible(), [str(index)])
        a.queue_pending.set(True)
        a._list()
        self.assertEqual(self.visible(), ["0", "4"])
        a.queue_pending.set(False)
        a._list()
        self.assertEqual(self.visible(), ["0", "1", "2", "3", "4"])

    def test_preview_error_preserves_open_batch(self):
        a = self.a
        a.data, a.folder = {"id": "active"}, Path("active")
        a._state = Mock(side_effect=OSError("offline"))
        with self.assertRaises(OSError):
            a._preview_state(self.rows[0])
        self.assertEqual((a.data, a.folder), ({"id": "active"}, Path("active")))

    def test_load_remembers_kind_after_read(self):
        a = self.a
        a.queue_kind.set(NAMES[3])
        self.select("4")
        a.load_row()
        a._read.assert_called_once_with(a.paths[0])
        a._go.assert_called_once_with(self.rows[4])
        self.assertEqual(a.review_kind, 3)

    def test_same_item_preserves_edits_and_resumes_all(self):
        a = self.a
        a.review_kind = 1
        a.folder, a.active, a.part = a.paths[0], self.rows[0], a.e.part
        self.select("0")
        a.load_row()
        self.assertIsNone(a.review_kind)
        a._leave.assert_not_called()
        a._go.assert_not_called()

    def test_stale_or_empty_candidate_cannot_discard_edits(self):
        a = self.a
        self.select("1")
        a.store.book["noise"] = {"sha256": "different"}
        with self.assertRaisesRegex(ValueError, "去噪范围"):
            a.load_row()
        a.store.book.clear()
        a._fresh.return_value = []
        with self.assertRaisesRegex(ValueError, "可新增"):
            a.load_row()
        a._leave.assert_not_called()
        a._go.assert_not_called()

    def test_undetected_manual_navigation_obeys_cancel(self):
        a = self.a
        self.select("2")
        a._leave.return_value = False
        a.load_row()
        a.v.set_interval.assert_not_called()
        a._leave.return_value = True
        a.load_row()
        a.v.set_interval.assert_called_once_with(1.1, 1.5, example=False, exact=True)
        a.v.set_side_mode.assert_called_once_with("left", [-1, 1])
        a.v.desk.set_page.assert_called_once_with("manual")
        a.e.set_mode.assert_called_once_with("box")
        a.e.set_class.assert_called_once_with(5)
        a.e.set_op.assert_called_once_with("replace")
        a._go.assert_not_called()
        self.assertEqual(a.store.mock_calls, [])

    def test_processed_facility_opens_linked_task(self):
        a = self.a
        a.store.book["automatic"] = {"batch-3": "t99"}
        self.select("3")
        a.load_row()
        a.w.open.assert_called_once()
        self.assertEqual(a.w.focus_id, "t99")
        a.w.refresh.assert_called_once()
        a._leave.assert_not_called()

    def test_no_manual_or_task_action_for_noise_or_empty_scope(self):
        self.assertFalse(_action({"category": 0}, "未检出", False))
        self.assertFalse(_action({"category": 0}, "已处理", False))
        self.assertFalse(_action({"category": 1, "details": {"target_points": 0}}, "未检出", False))


class Denoise(unittest.TestCase):
    def test_method_switch_and_reset_only_affect_selected_parameters(self):
        a = AutoDialogs()
        a.method = Value("统计去噪")
        a.params = [Value(s) for s in ("16", "1.5", "0.11", "5")]
        a._noise_buttons, a._noise_note = [Mock(), Mock()], Mock()
        a._noise_fields = [(Mock(), Mock(), Mock()) for _ in range(2)]
        a._noise_mode("半径去噪")
        a._noise_fields[0][1].configure.assert_called_with(textvariable=a.params[2])
        a._reset_noise()
        self.assertEqual([v.get() for v in a.params], ["16", "1.5", "0.03", "3"])
        a._noise_mode("统计去噪")
        a._noise_fields[1][1].configure.assert_called_with(textvariable=a.params[1])
        a._reset_noise()
        self.assertEqual([v.get() for v in a.params], ["12", "2.5", "0.03", "3"])
