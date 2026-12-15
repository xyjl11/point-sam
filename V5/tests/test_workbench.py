"""Controller and navigation checks that do not require a display."""
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

from src.auto_ui import AutoPanel
from src.workbench import Workbench, interval_at


class PlacementTests(TestCase):
    def test_input_is_left_edge(self):
        self.assertEqual(interval_at("12.25",(-25,100),.25),(12.25,12.5))

    def test_density_click_centres_the_span(self):
        self.assertEqual(interval_at(-3,(-20,0),2,True),(-4,-2))

    def test_does_not_clip_width_at_either_end(self):
        self.assertEqual(interval_at(9,(-5,5),1),(4,5))
        self.assertEqual(interval_at(-5,(-5,5),1,True),(-5,-4))
        self.assertEqual(interval_at(5,(-.5,.5),2),(-.5,.5))

    def test_bad_position_does_not_pass_validation(self):
        for value in ("","x","inf","-inf","NaN"):
            with self.subTest(value=value), self.assertRaises(ValueError):
                interval_at(value,(0,5),.4)
        for width in (0,-.1,5.1,float("nan")):
            with self.subTest(width=width), self.assertRaises(ValueError):
                interval_at(1,(0,5),width)


class KeyboardAndReviewTests(TestCase):
    def setUp(self):
        self.desk=Workbench.__new__(Workbench)
        self.desk.e=Mock(n=25)
        self.desk.e._drawing.return_value=False
        self.desk.a=SimpleNamespace(active={"category":1},initial_mask=object())
        self.desk.r=None

    def test_escape_aborts_only_the_unfinished_gesture(self):
        self.desk.e._drawing.return_value=True
        self.desk.cancel()
        self.desk.e.undo.assert_called_once_with()
        self.desk.e.clear.assert_not_called()

    @patch("src.workbench.messagebox.askyesno",return_value=False)
    def test_cannot_lose_edits_by_accident(self,ask):
        self.desk.cancel()
        ask.assert_called_once()
        self.desk.e.clear.assert_not_called()

    @patch("src.workbench.messagebox.askyesno")
    def test_original_automatic_candidate_stays_on_disk(self,ask):
        self.desk.e.candidate=self.desk.a.initial_mask
        self.desk.cancel()
        self.desk.e.clear.assert_called_once()
        ask.assert_not_called()

    def test_hidden_manual_selection_requires_inspection_before_commit(self):
        self.desk.a.active=None
        self.desk.inspector=SimpleNamespace(current="auto",page="auto")
        self.desk.set_page=Mock()
        self.desk.confirm()
        self.desk.set_page.assert_called_once_with("manual")
        self.desk.e.commit_button.invoke.assert_not_called()
        self.desk.inspector=SimpleNamespace(current="manual",page="manual")
        self.desk.confirm()
        self.desk.e.commit_button.invoke.assert_called_once()

    def test_confirmation_requires_the_same_review_and_both_painted_views(self):
        a=self.desk.a
        self.desk.inspector=SimpleNamespace(active=a.active)
        a._drawn=Mock(return_value=False)
        a.accept_button=Mock()
        self.desk.confirm()
        a.accept_button.invoke.assert_not_called()
        a._drawn.return_value=True
        self.desk.confirm()
        a.accept_button.invoke.assert_called_once()
        a.active={"category":4}
        self.desk.confirm()
        a.accept_button.invoke.assert_called_once()

    def test_circle_tool_does_not_reclassify_a_cabinet(self):
        self.desk.a.active={"category":3}
        self.desk.mode("pipe")
        self.desk.e.set_mode.assert_not_called()

    def test_category_filter_survives_next_and_skip_including_noise(self):
        a=AutoPanel.__new__(AutoPanel)
        rows=[dict(category=k,count=10,index=i) for i,k in enumerate((3,2,3,0,2,3))]
        a.data={"rows":rows}
        a.folder=None
        a._state=lambda r:"已跳过" if r["index"]==2 else "待核对"
        a._fresh=lambda folder,row:[1]
        a._go=Mock()
        for kind,i in ((3,5),(0,3),(None,1)):
            a.review_kind=kind
            a.next_row(0)
            a._go.assert_called_with(rows[i])

    def test_filtered_end_never_opens_another_category(self):
        a=AutoPanel.__new__(AutoPanel)
        a.review_kind=3
        a.data={"rows":[dict(category=3,count=3),dict(category=1,count=5)]}
        a.info,a.refresh,a._go=Mock(),Mock(),Mock()
        a.next_row(0)
        a._go.assert_not_called()
        self.assertIn("箱柜",a.info.set.call_args.args[0])
