"""Mass-editing time ranges in the Overview (app/views/overview_ranges.py):
select files with ctrl/shift-click, drag one edge of one red (skipped)
section, and the same edge of the matching section moves in every selected
file -- the other edge of each stays where it is.

The pure rules first (which edge matches, where it goes), on bare `Track`s;
then the gesture itself, on a real section. The numbers are the user's
case: ~10:12 episodes whose detected intro starts at 0:16 instead of 0:00.
"""
from __future__ import annotations

import pytest
from PyQt6.QtCore import QPoint, Qt
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QApplication

from app.controller import ProjectController
from app.views.overview_ranges import (
    DETECTING_CAPTION,
    REDETECT_MANY,
    REDETECT_ONE,
    RangesList,
    Track,
    matching_edge,
    moved_bounds,
)
from app.views.ranges_view import bound_keeps
from core.project import Source, TimeRange, TimeRanges

D = 612.4                     # 10:12, frames / fps


def track(keeps, duration: float = D, kinds: dict | None = None) -> Track:
    return Track(tuple(float(value) for span in keeps for value in span), duration, kinds or {})


def moved(reference: Track, index: int, value: float, target: Track) -> list[tuple[float, float]] | None:
    """The target's keeps once `reference`'s boundary `index` went to
    `value`; None when the target has no matching edge."""
    edge = matching_edge(reference, index, target)
    if edge is None:
        return None
    return bound_keeps(moved_bounds(reference, index, value, target, edge))


# --------------------------------------------------------------------------
# Which edge, and where it goes
# --------------------------------------------------------------------------

INTRO_START = 1               # the end of the keep before the intro: the intro's start


def test_the_intro_start_dragged_to_0_00_moves_every_intro_start_and_no_intro_end():
    reference = track([(0, 16), (181, 595)])
    assert moved(reference, INTRO_START, 0.0, track([(0, 16), (181, 594)])) == [(181, 594)]
    assert moved(reference, INTRO_START, 0.0, track([(0, 10), (175, 597)], 615.0)) == [(175, 597)]


def test_a_file_whose_intro_already_starts_at_0_00_has_no_such_edge():
    reference = track([(0, 16), (181, 595)])
    assert matching_edge(reference, INTRO_START, track([(175, 597)])) is None


def test_a_file_without_the_section_has_no_such_edge():
    reference = track([(0, 16), (181, 595)])
    assert matching_edge(reference, INTRO_START, track([])) is None


def test_the_outro_end_dragged_to_the_end_reaches_each_files_own_end():
    reference = track([(150, 1300), (1390, 1405)], 1405.3)        # a preview after the outro
    other = track([(150, 1302), (1392, 1410)], 1410.2)
    assert moved(reference, 2, 1405.0, other) == [(150, 1302)]


def test_a_mid_file_drag_shifts_each_files_edge_by_the_same_seconds():
    reference = track([(181, 595)])
    assert moved(reference, 1, 590.0, track([(175, 597)], 615.0)) == [(175, 592)]
    assert moved(reference, 1, 590.0, track([(181, 600)], 620.0)) == [(181, 595)]


def test_sections_late_in_the_file_are_matched_from_its_end():
    reference = track([(150, 500)], 600.0)                         # outro 500-600
    longer = track([(150, 800)], 900.0)                            # outro 800-900
    assert matching_edge(reference, 1, longer) == 1
    assert moved(reference, 1, 490.0, longer) == [(150, 790)]


def test_a_section_of_the_same_kind_wins_over_one_that_overlaps_more():
    reference = track([(0, 16), (181, 595)], kinds={(16.0, 181.0): "intro"})
    target = track([(0, 10), (100, 120), (300, 595)],
                   kinds={(10.0, 100.0): "", (120.0, 300.0): "intro"})
    assert matching_edge(reference, INTRO_START, target) == 3      # the intro's start, not the recap's


def test_a_plain_repeat_label_says_nothing_about_which_section_it_is():
    """Detection labels a matched block "repeat" when it is not at an edge of
    the file -- the same intro can be "intro" in one episode and "repeat" in
    another. Only intro and outro steer the match."""
    reference = track([(0, 16), (181, 595)], kinds={(16.0, 181.0): "repeat"})
    target = track([(0, 16), (181, 595)], kinds={(16.0, 181.0): "intro", (595.0, D): "repeat"})
    assert matching_edge(reference, INTRO_START, target) == INTRO_START


def test_a_keep_running_from_0_00_matches_only_another_keep_running_from_0_00():
    reference = track([(0, 600)])
    assert moved(reference, 0, 10.0, track([(0, 590)])) == [(10, 590)]
    assert matching_edge(reference, 0, track([(175, 597)])) is None


def test_a_moved_edge_stops_at_its_own_neighbour_and_closes_the_gap_as_a_drag_would():
    reference = track([(0, 100), (110, 500)])
    assert moved(reference, 1, 110.0, track([(0, 98), (130, 500)])) == [(0, 108), (130, 500)]
    assert moved(reference, 1, 110.0, track([(0, 104), (112, 500)])) == [(0, 500)]


# --------------------------------------------------------------------------
# The gesture
# --------------------------------------------------------------------------

NAMES = [f"ep{index}.mkv" for index in range(185, 191)]
STORED = {                                        # stored keeps, detected
    "ep185.mkv": [("02:55", "09:57")],             # intro from 0:00 already
    "ep186.mkv": [(None, "00:16"), ("03:01", "09:55")],
    "ep187.mkv": [(None, "00:16"), ("03:01", "09:53")],
    "ep188.mkv": [(None, "00:16"), ("03:01", "09:54")],
    "ep189.mkv": [(None, "00:16"), ("03:01", "09:55")],
    "ep190.mkv": [(None, "00:16"), ("03:01", "09:55")],
}


def settle() -> None:
    QApplication.processEvents()
    QApplication.processEvents()


@pytest.fixture
def controller(qapp, fake_runner, tmp_project):
    made = ProjectController(fake_runner, save_debounce_ms=10)
    made.open_folder(str(tmp_project(NAMES)))
    for name in NAMES:
        entry = made.entry(name)
        entry.media.duration = D
        entry.time_ranges = TimeRanges([TimeRange(start, end) for start, end in STORED[name]], Source.DETECTED)
    yield made
    made.shutdown(timeout=0.5)


@pytest.fixture
def section(controller):
    made = RangesList(controller)
    made.resize(1100, 600)
    made.show()
    made.set_active(True)
    settle()
    yield made
    made.close()
    made.deleteLater()


def at(section, name: str, time: float) -> QPoint:
    """The point in `name`'s row over `time` on its track."""
    row, timeline = section.row(name), section.timeline(name)
    return timeline.mapTo(row, QPoint(round(timeline.x_for(time)), timeline.height() // 2))


def drag(section, name: str, start: float, end_x: int | None = None, *, release: bool = True) -> None:
    row = section.row(name)
    QTest.mousePress(row, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, at(section, name, start))
    target = QPoint(end_x, at(section, name, start).y()) if end_x is not None else at(section, name, start)
    QTest.mouseMove(row, target)
    if release:
        QTest.mouseRelease(row, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, target)
    settle()


def stored(controller, name: str):
    ranges = controller.entry(name).time_ranges
    return ranges.source.value, [(r.start, r.end) for r in ranges.ranges]


def test_the_time_ranges_section_selects_rows(section):
    assert section.is_selectable()


def test_only_selected_rows_show_grips(section):
    section.set_selection(NAMES[1:3])
    assert section.timeline("ep186.mkv").grips() == [0.0, 16.0, 181.0, 595.0]
    assert section.timeline("ep189.mkv").grips() == []


def test_dragging_the_intro_start_to_the_left_edge_moves_it_in_every_selected_file(section, controller):
    clicked: list[str] = []
    section.file_clicked.connect(clicked.append)
    section.set_selection(["ep185.mkv", "ep186.mkv", "ep187.mkv", "ep188.mkv"])
    left = section.row("ep186.mkv").mapFrom(section.timeline("ep186.mkv"), QPoint(0, 0)).x() - 30

    drag(section, "ep186.mkv", 16.0, left)

    assert stored(controller, "ep186.mkv") == ("manual", [("3:01", "9:55")])
    assert stored(controller, "ep187.mkv") == ("manual", [("3:01", "9:53")])       # each keeps its own outro
    assert stored(controller, "ep188.mkv") == ("manual", [("3:01", "9:54")])
    assert stored(controller, "ep185.mkv") == ("detected", [("02:55", "09:57")])   # nothing to move
    assert stored(controller, "ep189.mkv") == ("detected", [(None, "00:16"), ("03:01", "09:55")])  # not selected
    assert controller.mass_undo() == ("time_ranges", 3)
    assert clicked == []


def test_every_selected_row_previews_the_drag_before_it_is_released(section, controller):
    section.set_selection(["ep186.mkv", "ep187.mkv"])
    drag(section, "ep186.mkv", 16.0, section.row("ep186.mkv").mapFrom(section.timeline("ep186.mkv"),
                                                                       QPoint(0, 0)).x(), release=False)
    for name in ("ep186.mkv", "ep187.mkv"):
        assert [span.start for span in section.timeline(name).spans() if span.keep] == [181.0]
    assert stored(controller, "ep187.mkv")[0] == "detected"                         # nothing written yet
    QTest.mouseRelease(section.row("ep186.mkv"), Qt.MouseButton.LeftButton)
    settle()
    assert stored(controller, "ep187.mkv")[0] == "manual"


def test_esc_cancels_a_drag_and_writes_nothing(section, controller):
    section.set_selection(["ep186.mkv", "ep187.mkv"])
    drag(section, "ep186.mkv", 16.0, 0, release=False)
    QTest.keyClick(section.scroll, Qt.Key.Key_Escape)
    QTest.mouseRelease(section.row("ep186.mkv"), Qt.MouseButton.LeftButton)
    settle()
    assert stored(controller, "ep186.mkv")[0] == "detected"
    assert [span.start for span in section.timeline("ep187.mkv").spans() if span.keep] == [0.0, 181.0]
    assert section.selection() == ["ep186.mkv", "ep187.mkv"]                         # Esc only cancelled


def test_a_grip_taken_and_let_go_without_moving_writes_nothing(section, controller):
    section.set_selection(["ep186.mkv", "ep187.mkv"])
    drag(section, "ep186.mkv", 16.0)
    assert stored(controller, "ep186.mkv")[0] == "detected"
    assert controller.mass_undo() is None


def test_a_press_off_the_grips_still_opens_the_file(section):
    clicked: list[str] = []
    section.file_clicked.connect(clicked.append)
    section.set_selection(["ep186.mkv"])
    QTest.mouseClick(section.row("ep186.mkv"), Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier,
                     at(section, "ep186.mkv", 400.0))
    QTest.mouseClick(section.row("ep189.mkv"), Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier,
                     at(section, "ep189.mkv", 16.0))                               # a grip, but not selected
    assert clicked == ["ep186.mkv", "ep189.mkv"]


# --------------------------------------------------------------------------
# Re-detect
# --------------------------------------------------------------------------

def test_a_rows_menu_redetects_the_selection(section, controller, fake_runner):
    jobs = len(fake_runner.of_kind("ranges"))
    section.set_selection(["ep186.mkv", "ep187.mkv"])
    (action,) = section.context_menu("ep187.mkv").actions()
    assert action.text() == REDETECT_MANY.format(n=2) == "Re-detect time ranges of 2 files"
    assert action.isEnabled()
    action.trigger()
    assert controller.entry("ep186.mkv").time_ranges is None
    assert controller.entry("ep187.mkv").time_ranges is None
    assert controller.entry("ep188.mkv").time_ranges is not None
    assert len(fake_runner.of_kind("ranges")) == jobs + 1
    assert controller.mass_undo() == ("redetect", 2)
    assert section.row("ep186.mkv").caption() == DETECTING_CAPTION == "detecting time ranges…"


def test_a_row_outside_the_selection_is_redetected_alone(section, controller):
    section.set_selection(["ep186.mkv"])
    (action,) = section.context_menu("ep189.mkv").actions()
    assert action.text() == REDETECT_ONE == "Re-detect time ranges"
    action.trigger()
    assert controller.entry("ep189.mkv").time_ranges is None
    assert controller.entry("ep186.mkv").time_ranges is not None


def test_a_folder_of_one_file_offers_no_redetect(qapp, fake_runner, tmp_project):
    controller = ProjectController(fake_runner, save_debounce_ms=10)
    controller.open_folder(str(tmp_project(["solo.mkv"])))
    made = RangesList(controller)
    made.set_active(True)
    (action,) = made.context_menu("solo.mkv").actions()
    assert not action.isEnabled()
    made.deleteLater()
    controller.shutdown(timeout=0.5)
