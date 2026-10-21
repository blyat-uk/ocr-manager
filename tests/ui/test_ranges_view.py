"""Plan 3C Task 4: the Time ranges tab and the shared timeline
(app/views/ranges_view.py).

Nothing is decoded: the timeline draws from `entry.time_ranges`,
`evidence["ranges"]` and `evidence["audio"]`, all constructed here. The
numbers are the brief's: a 27:08 episode with a 0:00-2:33 intro block and a
23:05-27:08 outro block, both matched in 5 files, and a speech span at
23:20-24:15 that falls inside the outro.
"""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest
from PyQt6.QtCore import QEvent, QPointF, Qt
from PyQt6.QtGui import QColor, QMouseEvent
from PyQt6.QtWidgets import QApplication

from app.controller import ProjectController
from app.theme import tokens
from app.views import ranges_view
from app.views.crop_view import CropTab
from app.views.ranges_view import (
    ADD_HERE_TEXT,
    DELETE_RANGE_TEXT,
    EDIT_NOTE,
    NO_DURATION_TEXT,
    NOTE_TEXT,
    DETECTING_TEXT,
    PAGE_MARGIN,
    REDETECT_QUESTION,
    REDETECT_TEXT,
    REDETECT_TITLE,
    TIMELINE_HEIGHT,
    TIMELINE_MAX_HEIGHT,
    TRACK_HEIGHT,
    UNREADABLE_TEXT,
    KeepRow,
    RangesTab,
    Timeline,
    WarningRow,
    with_added_range,
    with_range_at,
)
from app.views.stage import Stage, StageTab
from app.views.tabs import evidence_tabs
from core.project import Crop, Source, TimeRange, TimeRanges
from core.project.ocr_kwargs import ocr_call_for

REPO_ROOT = Path(__file__).resolve().parents[2]
NAME = "ep01.mkv"
OTHERS = ["ep02.mkv", "ep03.mkv"]
DURATION = 1628.0                      # 27:08 exactly ...
FRACTIONAL = 1628.44                   # ... and as a real file has it: frames / fps
INTRO_END = 153.0                      # 2:33
OUTRO_START = 1385.0                   # 23:05
OTHER_DURATIONS = {"ep02.mkv": 1418.0, "ep03.mkv": 1628.0}     # 23:38, 27:08

SPEECH = [(200.0, 260.0), (400.0, 470.0), (700.0, 760.0),
          (1000.0, 1080.0), (1300.0, 1360.0), (1400.0, 1455.0)]
WARN_SPEECH = (1400.0, 1455.0)         # 23:20-24:15, inside the outro block


def blocks() -> list[dict]:
    return [{"start_sec": 0.0, "end_sec": INTRO_END, "kind": "intro",
             "matched_files": 5, "score": 0.98},
            {"start_sec": OUTRO_START, "end_sec": DURATION, "kind": "outro",
             "matched_files": 5, "score": 0.96}]


def envelope(bins: int = 600) -> list[float]:
    """A deterministic 0..1 envelope: loud in the middle, quiet at the ends."""
    return [round(0.2 + 0.8 * abs(((index % 40) / 20.0) - 1.0), 4) for index in range(bins)]


def ranges_evidence(*, duration: float = DURATION, block_list=None) -> dict:
    return {"blocks": blocks() if block_list is None else block_list, "duration": float(duration)}


def audio_evidence(*, speech=SPEECH, duration: float = DURATION) -> dict:
    return {"envelope": envelope(), "speech": [[s, e] for s, e in speech], "duration": float(duration)}


def crop_evidence(times=(120.0, 600.0, 1200.0)) -> dict:
    return {"frame_size": [1920, 1080],
            "samples": [{"time": float(t), "kept": True, "lines": 1,
                         "boxes": [[288, 784, 1344, 55]]} for t in times]}


# --------------------------------------------------------------------------
# Fixtures
# --------------------------------------------------------------------------

def settle() -> None:
    QApplication.processEvents()


class Calls:
    """Record every call of one controller method (and still run it)."""

    def __init__(self, controller, name: str):
        self.calls: list[tuple] = []
        original = getattr(controller, name)

        def wrapper(*args, **kwargs):
            self.calls.append(args)
            return original(*args, **kwargs)

        setattr(controller, name, wrapper)

    def last(self) -> tuple:
        assert self.calls, "no call recorded"
        return self.calls[-1]


@pytest.fixture(params=[DURATION, FRACTIONAL], ids=["whole-second", "fractional"])
def duration(request) -> float:
    """Every test runs at both durations. A real one is frames / fps and
    lands between whole seconds, which is exactly where "to the end of the
    file" used to be unreachable: a boundary snapped to 1628 could never
    equal a duration of 1628.44."""
    return request.param


@pytest.fixture
def controller(qapp, fake_runner, tmp_project, duration):
    made = ProjectController(fake_runner, save_debounce_ms=10)
    made.open_folder(str(tmp_project([NAME, *OTHERS])))
    made.entry(NAME).media.duration = duration
    yield made
    made.shutdown(timeout=0.5)


def give_values(controller, name: str = NAME, *, keep=((INTRO_END, OUTRO_START),),
                duration: float | None = None, ranges=True, audio=True, crop=False) -> None:
    """`duration=None` keeps whatever the `duration` fixture put on the file."""
    entry = controller.entry(name)
    if duration is not None:
        entry.media.duration = duration
    duration = entry.media.duration
    if keep is not None:
        entry.time_ranges = TimeRanges(
            [TimeRange(_clock(start), _clock(end)) for start, end in keep], Source.DETECTED)
    if ranges:
        entry.evidence["ranges"] = ranges_evidence(duration=duration)
    if audio:
        entry.evidence["audio"] = audio_evidence(duration=duration)
    if crop:
        entry.evidence["crop"] = crop_evidence()
    for other, other_duration in OTHER_DURATIONS.items():
        controller.entry(other).media.duration = other_duration


def _clock(seconds: float) -> str:
    total = int(seconds)
    hours, remainder = divmod(total, 3600)
    minutes, secs = divmod(remainder, 60)
    return f"{hours}:{minutes:02d}:{secs:02d}" if hours else f"{minutes}:{secs:02d}"


@pytest.fixture
def tab(controller):
    give_values(controller)
    made = RangesTab(controller)
    page = made.page()
    page.resize(880, 420)
    page.show()
    made.inspector_panel().resize(322, 400)
    made.set_file(NAME)
    made.timeline.resize(800, 68)
    settle()
    yield made
    page.close()
    page.deleteLater()


# --------------------------------------------------------------------------
# Mouse helpers (tests/ui/test_crop_view.py's, verbatim in spirit)
# --------------------------------------------------------------------------

def _send(widget, kind, point: QPointF, button, buttons) -> None:
    event = QMouseEvent(kind, point, point, QPointF(widget.mapToGlobal(point.toPoint())),
                        button, buttons, Qt.KeyboardModifier.NoModifier)
    QApplication.sendEvent(widget, event)


def press(widget, point: QPointF) -> None:
    _send(widget, QEvent.Type.MouseButtonPress, point, Qt.MouseButton.LeftButton,
          Qt.MouseButton.LeftButton)


def drag_to(widget, point: QPointF) -> None:
    _send(widget, QEvent.Type.MouseMove, point, Qt.MouseButton.NoButton,
          Qt.MouseButton.LeftButton)


def release(widget, point: QPointF) -> None:
    _send(widget, QEvent.Type.MouseButtonRelease, point, Qt.MouseButton.LeftButton,
          Qt.MouseButton.NoButton)


def double_click(widget, point: QPointF) -> None:
    press(widget, point)
    _send(widget, QEvent.Type.MouseButtonDblClick, point, Qt.MouseButton.LeftButton,
          Qt.MouseButton.LeftButton)
    release(widget, point)


def drag_grip(timeline: Timeline, from_time: float, to_x: float) -> None:
    start = QPointF(timeline.x_for(from_time), 26.0)
    end = QPointF(float(to_x), 26.0)
    press(timeline, start)
    drag_to(timeline, end)
    release(timeline, end)


def click_at(timeline: Timeline, time: float) -> None:
    point = QPointF(timeline.x_for(time), 26.0)
    press(timeline, point)
    release(timeline, point)


# --------------------------------------------------------------------------
# Geometry
# --------------------------------------------------------------------------

@pytest.fixture
def bare(controller):
    """A Timeline of its own, outside any layout: its width is the test's."""
    give_values(controller)
    made = Timeline(controller, mode="edit")
    made.set_file(NAME)
    made.resize(800, 68)
    yield made
    made.deleteLater()


@pytest.fixture
def bare_compact(controller):
    """The same, in the read-only compact mode the Crop and Brightness tabs
    mount under their stages (ruling B5)."""
    give_values(controller)
    made = Timeline(controller, mode="compact")
    made.set_file(NAME)
    made.resize(800, 68)
    yield made
    made.deleteLater()


def test_time_maps_to_x_across_the_full_width_at_any_width(bare, duration):
    timeline = bare
    for width in (800, 431):
        timeline.resize(width, 68)
        assert timeline.x_for(0.0) == pytest.approx(0.0)
        assert timeline.x_for(duration) == pytest.approx(width)
        assert timeline.x_for(duration / 2) == pytest.approx(width / 2)
        assert timeline.time_at(width / 2) == pytest.approx(duration / 2)
        assert timeline.time_at(timeline.x_for(OUTRO_START)) == pytest.approx(OUTRO_START)


def test_out_of_range_times_and_positions_clamp(bare, duration):
    timeline = bare
    assert timeline.x_for(-40.0) == pytest.approx(0.0)
    assert timeline.x_for(duration + 500) == pytest.approx(800.0)
    assert timeline.time_at(-20.0) == pytest.approx(0.0)
    assert timeline.time_at(9000.0) == pytest.approx(duration)


# --------------------------------------------------------------------------
# Spans, labels and sub-lines
# --------------------------------------------------------------------------

def test_the_track_shows_the_intro_keep_and_outro_with_the_mockups_copy(tab, duration):
    spans = tab.timeline.spans()
    assert [(span.start, span.end, span.keep) for span in spans] == [
        (0.0, INTRO_END, False), (INTRO_END, OUTRO_START, True), (OUTRO_START, duration, False)]
    assert [span.label for span in spans] == [
        "INTRO · 0:00–2:33", "KEEP · 2:33–23:05", "OUTRO · 23:05–27:08"]
    assert [span.detail for span in spans] == [
        "matches 4 episodes · 98%", "20:32 of OCR", "matches 4 episodes · 96%"]


def test_a_skip_span_takes_the_block_it_overlaps_most(controller):
    """Two blocks inside one skip span: the bigger overlap names it."""
    give_values(controller, keep=((600.0, 1200.0),), ranges=False)
    controller.entry(NAME).evidence["ranges"] = ranges_evidence(block_list=[
        {"start_sec": 0.0, "end_sec": 60.0, "kind": "repeat", "matched_files": 3, "score": 0.5},
        {"start_sec": 100.0, "end_sec": 500.0, "kind": "intro", "matched_files": 5, "score": 0.9},
    ])
    made = RangesTab(controller)
    made.set_file(NAME)
    made.timeline.resize(800, 68)
    settle()
    first = made.timeline.spans()[0]
    assert first.label == "INTRO · 0:00–10:00"
    assert first.detail == "matches 4 episodes · 90%"


def test_a_skip_span_with_no_block_is_still_drawn_and_labelled(controller):
    give_values(controller, keep=((60.0, 600.0),), ranges=False, audio=False)
    made = RangesTab(controller)
    made.set_file(NAME)
    made.timeline.resize(800, 68)
    settle()
    spans = made.timeline.spans()
    assert [span.keep for span in spans] == [False, True, False]
    assert spans[0].label == "SKIP · 0:00–1:00"
    assert spans[0].detail == ""


def test_a_whole_file_entry_with_no_evidence_is_one_keep_span_and_no_warnings(controller, duration):
    entry = controller.entry(NAME)
    entry.time_ranges = None
    made = RangesTab(controller)
    made.set_file(NAME)
    made.timeline.resize(800, 68)
    settle()
    spans = made.timeline.spans()
    assert [(span.start, span.end, span.keep) for span in spans] == [(0.0, duration, True)]
    assert spans[0].label == "KEEP · 0:00–27:08"
    assert made.timeline.speech_segments() == []
    assert made.timeline.envelope() == []
    assert made.warning_texts() == []
    assert made.inspector_panel().keep_rows() == [("Keep", "whole file")]


def test_an_empty_manual_range_list_is_the_whole_file_too(controller, duration):
    give_values(controller, keep=())
    made = RangesTab(controller)
    made.set_file(NAME)
    made.timeline.resize(800, 68)
    settle()
    assert [(span.start, span.end) for span in made.timeline.spans()] == [(0.0, duration)]
    assert made.timeline.spans()[0].keep


def test_overlapping_stored_ranges_are_drawn_as_one_keep(controller):
    """Sorting alone leaves the boundaries out of order, and a grip between
    two of them snaps backwards."""
    give_values(controller, keep=((INTRO_END, 700.0), (600.0, OUTRO_START)))
    made = RangesTab(controller)
    made.set_file(NAME)
    settle()
    assert made.timeline.keeps() == [(INTRO_END, OUTRO_START)]
    assert made.timeline.grips() == [INTRO_END, OUTRO_START]
    assert made.inspector_panel().keep_rows() == [("Keep", "2:33 → 23:05")]


def test_a_stored_range_that_cannot_be_read_is_named_never_redrawn(controller):
    """The one thing the timeline must not do is disagree with the run: an
    unreadable range is left alone and said out loud, not quietly turned into
    a range that starts at 0:00."""
    give_values(controller, keep=None)
    controller.entry(NAME).time_ranges = TimeRanges(
        [TimeRange("nonsense", "10:00"), TimeRange("2:33", "23:05")], Source.MANUAL)
    made = RangesTab(controller)
    made.set_file(NAME)
    settle()
    assert made.timeline.keeps() == [(INTRO_END, OUTRO_START)]
    assert made.status_text() == UNREADABLE_TEXT.format(values="nonsense → 10:00")
    assert made.status_tone() == "warn"
    assert made.inspector_panel().keep_rows() == [("Keep", "2:33 → 23:05")]


def test_an_inverted_stored_range_is_named_too_and_is_not_whole_file(controller):
    give_values(controller, keep=None)
    controller.entry(NAME).time_ranges = TimeRanges([TimeRange("10:00", "2:00")], Source.MANUAL)
    made = RangesTab(controller)
    made.set_file(NAME)
    settle()
    assert made.timeline.keeps() == []
    assert made.status_text() == UNREADABLE_TEXT.format(values="10:00 → 2:00")
    assert made.inspector_panel().keep_rows() == []       # stored, but not "whole file"


def test_a_readable_file_says_nothing(tab):
    assert tab.status_text() == ""


def test_without_a_duration_the_tab_says_so_rather_than_drawing_nothing(controller):
    give_values(controller, ranges=False, audio=False)
    controller.entry(NAME).media.duration = 0.0
    made = RangesTab(controller)
    made.set_file(NAME)
    settle()
    assert made.timeline.spans() == []
    assert made.status_text() == NO_DURATION_TEXT
    assert made.status_tone() == ""


def test_the_duration_falls_back_to_the_ranges_evidence(controller, duration):
    give_values(controller)
    controller.entry(NAME).media.duration = 0.0
    made = RangesTab(controller)
    made.set_file(NAME)
    settle()
    assert made.timeline.duration() == pytest.approx(duration)


# --------------------------------------------------------------------------
# Grips and editing
# --------------------------------------------------------------------------

def test_the_grips_sit_at_every_keep_boundary_in_edit_mode(tab):
    assert tab.timeline.grips() == [INTRO_END, OUTRO_START]


def test_dragging_a_grip_commits_one_snapped_range(tab, controller):
    calls = Calls(controller, "set_time_ranges")
    timeline = tab.timeline
    drag_grip(timeline, INTRO_END, timeline.x_for(300.4))
    assert calls.calls == [(NAME, [("5:00", "23:05")])]


def test_a_grip_dragged_past_the_duration_stores_an_open_end(tab, controller):
    calls = Calls(controller, "set_time_ranges")
    drag_grip(tab.timeline, OUTRO_START, 5_000.0)
    assert calls.calls == [(NAME, [("2:33", None)])]


def test_a_keep_that_reaches_the_end_leaves_no_sliver(tab, controller, duration):
    """A duration is frames / fps: a boundary snapped to whole seconds can
    land just short of it, which would store a closed end, draw an
    ungrabbable skip sliver and stop the run early."""
    drag_grip(tab.timeline, OUTRO_START, 5_000.0)
    assert [(span.start, span.end, span.keep) for span in tab.timeline.spans()] == [
        (0.0, INTRO_END, False), (INTRO_END, duration, True)]
    project = controller.project
    assert ocr_call_for(project.files[NAME], project.folder, project.path).time_ranges == [("2:33", "")]


def test_a_boundary_dragged_within_a_second_of_the_end_takes_the_end(tab, controller, duration):
    calls = Calls(controller, "set_time_ranges")
    drag_grip(tab.timeline, OUTRO_START, tab.timeline.x_for(duration - 0.4))
    assert calls.calls == [(NAME, [("2:33", None)])]


def test_a_grip_dragged_before_zero_stores_an_open_start(tab, controller):
    calls = Calls(controller, "set_time_ranges")
    drag_grip(tab.timeline, INTRO_END, -400.0)
    assert calls.calls == [(NAME, [(None, "23:05")])]


def test_a_grip_is_clamped_by_its_neighbouring_boundary(tab, controller, duration):
    calls = Calls(controller, "set_time_ranges")
    drag_grip(tab.timeline, INTRO_END, tab.timeline.x_for(duration))
    assert calls.calls == [(NAME, [("23:04", "23:05")])]


def test_a_drag_commits_once_on_release_not_on_every_move(tab, controller):
    calls = Calls(controller, "set_time_ranges")
    timeline = tab.timeline
    press(timeline, QPointF(timeline.x_for(INTRO_END), 26.0))
    for time in (200.0, 240.0, 300.0):
        drag_to(timeline, QPointF(timeline.x_for(time), 26.0))
    assert calls.calls == []
    assert timeline.spans()[1].start == pytest.approx(300.0)     # the drag previews live
    release(timeline, QPointF(timeline.x_for(300.0), 26.0))
    assert calls.calls == [(NAME, [("5:00", "23:05")])]


def test_taking_a_grip_without_moving_it_commits_nothing(tab, controller):
    """A MANUAL write of the same times would freeze the detected value."""
    calls = Calls(controller, "set_time_ranges")
    point = QPointF(tab.timeline.x_for(INTRO_END), 26.0)
    press(tab.timeline, point)
    release(tab.timeline, point)
    assert calls.calls == []
    assert controller.entry(NAME).time_ranges.source == Source.DETECTED


def test_a_press_away_from_a_grip_does_not_edit(tab, controller):
    calls = Calls(controller, "set_time_ranges")
    timeline = tab.timeline
    drag_grip(timeline, 700.0, timeline.x_for(800.0))
    assert calls.calls == []


def test_the_edited_ranges_round_trip_into_the_ocr_call(tab, controller):
    drag_grip(tab.timeline, INTRO_END, tab.timeline.x_for(300.0))
    settle()
    project = controller.project
    call = ocr_call_for(project.files[NAME], project.folder, project.path)
    assert call.time_ranges == [("5:00", "23:05")]
    drag_grip(tab.timeline, OUTRO_START, 5_000.0)
    settle()
    call = ocr_call_for(project.files[NAME], project.folder, project.path)
    assert call.time_ranges == [("5:00", "")]


# --- a grip dropped on the boundary beyond it removes the span between -----

MIDDLE = (("2:33", "10:00"), ("12:00", "14:00"), ("16:00", "23:05"))


def give_ranges(controller, tab, *ranges) -> None:
    """Store `ranges` as text (None is an open start or end, which
    `give_values`' whole-second clocks cannot say) and redraw."""
    controller.entry(NAME).time_ranges = TimeRanges(
        [TimeRange(start, end) for start, end in ranges], Source.DETECTED)
    tab.refresh()
    settle()


def test_dragging_the_last_keeps_start_past_the_end_removes_it(tab, controller, duration):
    """The user's case: a keep left after the outro (a next-episode preview)
    dragged away must go, not stop a second short as a scrap that still
    gets OCR'd."""
    give_ranges(controller, tab, ("2:33", "23:05"), ("27:00", None))
    calls = Calls(controller, "set_time_ranges")
    drag_grip(tab.timeline, 1620.0, 5_000.0)
    assert calls.calls == [(NAME, [("2:33", "23:05")])]
    assert controller.entry(NAME).time_ranges.source == Source.MANUAL
    assert tab.timeline.grips() == [INTRO_END, OUTRO_START]
    assert [(span.start, span.end, span.keep) for span in tab.timeline.spans()] == [
        (0.0, INTRO_END, False), (INTRO_END, OUTRO_START, True), (OUTRO_START, duration, False)]
    project = controller.project
    assert ocr_call_for(project.files[NAME], project.folder, project.path).time_ranges == [("2:33", "23:05")]


def test_the_last_keeps_start_dropped_within_a_second_of_the_end_removes_it(tab, controller, duration):
    """A fractional duration is no whole second: the grip can only snap near it."""
    give_ranges(controller, tab, ("2:33", "23:05"), ("27:00", None))
    calls = Calls(controller, "set_time_ranges")
    drag_grip(tab.timeline, 1620.0, tab.timeline.x_for(duration - 0.4))
    assert calls.calls == [(NAME, [("2:33", "23:05")])]


@pytest.mark.parametrize("to_x", [0.0, -400.0], ids=["edge", "past"])
def test_dragging_the_first_keeps_end_to_the_start_removes_it(tab, controller, to_x):
    give_ranges(controller, tab, (None, "1:00"), ("2:33", "23:05"))
    calls = Calls(controller, "set_time_ranges")
    drag_grip(tab.timeline, 60.0, to_x)
    assert calls.calls == [(NAME, [("2:33", "23:05")])]


@pytest.mark.parametrize("onto", [840.0, 840.0 - 0.4, 900.0], ids=["onto", "within-a-second", "past"])
def test_dragging_a_keeps_start_onto_its_end_removes_it(tab, controller, onto):
    give_ranges(controller, tab, *MIDDLE)
    calls = Calls(controller, "set_time_ranges")
    drag_grip(tab.timeline, 720.0, tab.timeline.x_for(onto))
    assert calls.calls == [(NAME, [("2:33", "10:00"), ("16:00", "23:05")])]
    assert controller.entry(NAME).time_ranges.source == Source.MANUAL
    assert tab.timeline.grips() == [INTRO_END, 600.0, 960.0, OUTRO_START]


@pytest.mark.parametrize("onto", [720.0, 720.0 + 0.4, 660.0], ids=["onto", "within-a-second", "past"])
def test_dragging_a_keeps_end_onto_its_start_removes_it(tab, controller, onto):
    give_ranges(controller, tab, *MIDDLE)
    calls = Calls(controller, "set_time_ranges")
    drag_grip(tab.timeline, 840.0, tab.timeline.x_for(onto))
    assert calls.calls == [(NAME, [("2:33", "10:00"), ("16:00", "23:05")])]


@pytest.mark.parametrize("onto", [720.0, 720.0 - 0.4], ids=["onto", "within-a-second"])
def test_dragging_a_keeps_end_onto_the_next_keeps_start_joins_them(tab, controller, onto):
    give_ranges(controller, tab, ("2:33", "10:00"), ("12:00", "23:05"))
    calls = Calls(controller, "set_time_ranges")
    drag_grip(tab.timeline, 600.0, tab.timeline.x_for(onto))
    assert calls.calls == [(NAME, [("2:33", "23:05")])]
    assert controller.entry(NAME).time_ranges.source == Source.MANUAL
    assert tab.timeline.grips() == [INTRO_END, OUTRO_START]


@pytest.mark.parametrize("onto", [600.0, 600.0 + 0.4], ids=["onto", "within-a-second"])
def test_dragging_a_keeps_start_onto_the_previous_keeps_end_joins_them(tab, controller, onto):
    give_ranges(controller, tab, ("2:33", "10:00"), ("12:00", "23:05"))
    calls = Calls(controller, "set_time_ranges")
    drag_grip(tab.timeline, 720.0, tab.timeline.x_for(onto))
    assert calls.calls == [(NAME, [("2:33", "23:05")])]


def test_joining_two_keeps_into_the_whole_file_stores_none(tab, controller, duration):
    give_ranges(controller, tab, (None, "10:00"), ("12:00", None))
    calls = Calls(controller, "set_time_ranges")
    drag_grip(tab.timeline, 600.0, tab.timeline.x_for(720.0))
    assert calls.calls == [(NAME, None)]
    assert controller.entry(NAME).time_ranges.source == Source.MANUAL
    assert controller.entry(NAME).time_ranges.ranges == []
    assert [(span.start, span.end, span.keep) for span in tab.timeline.spans()] == [(0.0, duration, True)]


def test_a_removal_previews_live_and_dragging_back_before_release_loses_nothing(tab, controller, duration):
    give_ranges(controller, tab, *MIDDLE)
    calls = Calls(controller, "set_time_ranges")
    timeline = tab.timeline
    press(timeline, QPointF(timeline.x_for(720.0), 26.0))
    drag_to(timeline, QPointF(timeline.x_for(840.0), 26.0))
    assert calls.calls == []
    assert [(span.start, span.end, span.keep) for span in timeline.spans()] == [
        (0.0, INTRO_END, False), (INTRO_END, 600.0, True), (600.0, 960.0, False),
        (960.0, OUTRO_START, True), (OUTRO_START, duration, False)]
    drag_to(timeline, QPointF(timeline.x_for(780.0), 26.0))
    release(timeline, QPointF(timeline.x_for(780.0), 26.0))
    assert calls.calls == [(NAME, [("2:33", "10:00"), ("13:00", "14:00"), ("16:00", "23:05")])]


def test_the_only_keeps_end_stops_a_second_after_its_start(tab, controller):
    """An empty list is the whole file: dragging the last keep away would OCR
    everything the user was closing it down on."""
    calls = Calls(controller, "set_time_ranges")
    drag_grip(tab.timeline, OUTRO_START, -400.0)
    assert calls.calls == [(NAME, [("2:33", "2:34")])]


# --------------------------------------------------------------------------
# Speech lane and warnings
# --------------------------------------------------------------------------

def test_the_speech_lane_draws_every_span_and_warns_only_inside_a_skip(tab):
    timeline = tab.timeline
    assert timeline.speech_segments() == [tuple(span) for span in SPEECH]
    assert timeline.warn_spans() == [WARN_SPEECH]


def test_a_speech_span_crossing_a_boundary_warns_only_for_the_part_inside(controller):
    give_values(controller, audio=False)
    controller.entry(NAME).evidence["audio"] = audio_evidence(speech=[(1370.0, 1420.0)])
    made = RangesTab(controller)
    made.set_file(NAME)
    made.timeline.resize(800, 68)
    settle()
    assert made.timeline.speech_segments() == [(1370.0, 1420.0)]
    assert made.timeline.warn_spans() == [(OUTRO_START, 1420.0)]


def test_the_warning_row_names_the_span_and_the_block(tab):
    assert tab.warning_texts() == ["⚠ Speech at 23:20–24:15 falls inside the outro block"]
    assert tab.note.text() == NOTE_TEXT


def test_extend_keep_covers_the_speech_and_commits_whole_seconds(tab, controller):
    calls = Calls(controller, "set_time_ranges")
    tab.extend_buttons()[0].click()
    assert calls.calls == [(NAME, [("2:33", "24:15")])]


def test_extend_keep_reaches_back_when_the_speech_is_before_the_keep(controller):
    give_values(controller, audio=False)
    controller.entry(NAME).evidence["audio"] = audio_evidence(speech=[(100.4, 140.2)])
    made = RangesTab(controller)
    made.set_file(NAME)
    made.timeline.resize(800, 68)
    settle()
    calls = Calls(controller, "set_time_ranges")
    assert made.warning_texts() == ["⚠ Speech at 1:40–2:20 falls inside the intro block"]
    made.extend_buttons()[0].click()
    assert calls.calls == [(NAME, [("1:40", "23:05")])]


def test_no_warning_row_when_every_speech_span_is_kept(controller):
    give_values(controller, audio=False)
    controller.entry(NAME).evidence["audio"] = audio_evidence(speech=[(400.0, 470.0)])
    made = RangesTab(controller)
    made.set_file(NAME)
    settle()
    assert made.warning_texts() == []
    assert made.extend_buttons() == []


def test_the_speech_in_skip_check_runs_once_per_state(tab, monkeypatch):
    """`warnings()` is read from paintEvent as well as from the tab, so it
    must not re-run the check on every repaint."""
    original = ranges_view.speech_in_skips
    calls: list[tuple] = []

    def counted(*args):
        calls.append(args)
        return original(*args)

    monkeypatch.setattr(ranges_view, "speech_in_skips", counted)
    tab.timeline.warnings()
    tab.timeline.warnings()
    tab.timeline.grab()
    assert calls == []                               # nothing has changed since the tab was built
    tab.timeline.commit([(INTRO_END, 900.0)])        # a new state: checked once ...
    tab.timeline.warnings()
    tab.timeline.grab()
    assert len(calls) == 1                           # ... and not again per repaint


# --------------------------------------------------------------------------
# The inspector panel
# --------------------------------------------------------------------------

def test_the_panel_lists_one_row_per_keep_range(controller):
    give_values(controller, keep=((INTRO_END, 600.0), (700.0, OUTRO_START)))
    made = RangesTab(controller)
    made.set_file(NAME)
    settle()
    assert made.inspector_panel().keep_rows() == [("Keep", "2:33 → 10:00"), ("Keep", "11:40 → 23:05")]


def test_removing_a_range_commits_the_rest(controller):
    give_values(controller, keep=((INTRO_END, 600.0), (700.0, OUTRO_START)))
    made = RangesTab(controller)
    made.set_file(NAME)
    settle()
    calls = Calls(controller, "set_time_ranges")
    made.inspector_panel().remove_buttons()[1].click()
    assert calls.calls == [(NAME, [("2:33", "10:00")])]


def test_a_second_refresh_leaves_no_row_behind(tab):
    """A row only removed from the layout stays a child of the panel, at its
    default size, painting over everything under it -- which is how the
    panel's buttons went missing. `held` stands in for whatever outlives the
    refresh that dropped the row (a row's own signal connections do)."""
    panel, page = tab.inspector_panel(), tab.page()
    held = panel.findChildren(KeepRow) + page.findChildren(WarningRow)
    assert len(held) == 2
    tab.refresh()
    tab.refresh()
    rows = panel.findChildren(KeepRow) + page.findChildren(WarningRow)
    assert len(panel.findChildren(KeepRow)) == 1
    assert len(page.findChildren(WarningRow)) == 1
    assert not set(rows) & set(held)
    assert not panel.add_button.isHidden()


def test_add_range_puts_a_minute_in_the_largest_skip_gap(tab, controller):
    calls = Calls(controller, "set_time_ranges")
    tab.inspector_panel().add_button.click()
    assert calls.calls == [(NAME, [("2:33", "23:05"), ("24:36", "25:36")])]


def test_add_range_skips_a_gap_too_small_to_hold_a_range():
    """The 0.4 s between these two keeps cannot hold a range at all: adding a
    zero-length one there is worse than adding none."""
    keeps = [(0.0, 100.0), (100.4, 200.0)]
    assert with_added_range(keeps, 200.0) == keeps


def test_add_range_never_starts_inside_the_keep_before_it():
    assert with_added_range([(0.0, 2.5)], 40.0) == [(0.0, 2.5), (3.0, 40.0)]


def test_add_range_on_a_whole_file_keeps_the_first_minute(controller):
    give_values(controller, keep=())
    made = RangesTab(controller)
    made.set_file(NAME)
    settle()
    calls = Calls(controller, "set_time_ranges")
    made.inspector_panel().add_button.click()
    assert calls.calls == [(NAME, [(None, "1:00")])]


def test_use_whole_file_commits_none(tab, controller):
    calls = Calls(controller, "set_time_ranges")
    tab.inspector_panel().whole_file_button.click()
    assert calls.calls == [(NAME, None)]
    assert controller.entry(NAME).time_ranges.source == Source.MANUAL
    assert controller.entry(NAME).time_ranges.ranges == []


def test_the_panel_says_how_to_edit_the_track(tab):
    assert tab.inspector_panel().edit_note.text() == EDIT_NOTE


# --------------------------------------------------------------------------
# The track's right-click menu
# --------------------------------------------------------------------------

def menu_actions(menu) -> dict:
    return {action.text(): action for action in menu.actions() if not action.isSeparator()}


def test_right_clicking_a_keep_range_deletes_it(controller):
    give_values(controller, keep=((INTRO_END, 600.0), (700.0, OUTRO_START)))
    made = RangesTab(controller)
    made.set_file(NAME)
    made.timeline.resize(800, 68)
    settle()
    calls = Calls(controller, "set_time_ranges")
    actions = menu_actions(made.timeline.context_menu(made.timeline.x_for(400.0)))
    assert list(actions) == [DELETE_RANGE_TEXT]
    actions[DELETE_RANGE_TEXT].trigger()
    assert calls.calls == [(NAME, [("11:40", "23:05")])]
    assert made.inspector_panel().keep_rows() == [("Keep", "11:40 → 23:05")]


def test_deleting_the_only_range_keeps_the_whole_file_as_the_x_does(tab, controller):
    calls = Calls(controller, "set_time_ranges")
    menu_actions(tab.timeline.context_menu(tab.timeline.x_for(600.0)))[DELETE_RANGE_TEXT].trigger()
    assert calls.calls == [(NAME, None)]


def test_right_clicking_a_skipped_block_adds_a_minute_centred_on_the_click(tab, controller):
    calls = Calls(controller, "set_time_ranges")
    actions = menu_actions(tab.timeline.context_menu(tab.timeline.x_for(1500.4)))
    assert list(actions) == [ADD_HERE_TEXT]
    assert actions[ADD_HERE_TEXT].isEnabled()
    actions[ADD_HERE_TEXT].trigger()
    assert calls.calls == [(NAME, [("2:33", "23:05"), ("24:30", "25:30")])]


def test_a_range_added_at_the_start_of_the_file_has_an_open_start(tab, controller):
    calls = Calls(controller, "set_time_ranges")
    menu_actions(tab.timeline.context_menu(tab.timeline.x_for(10.0)))[ADD_HERE_TEXT].trigger()
    assert calls.calls == [(NAME, [(None, "0:40"), ("2:33", "23:05")])]


def test_a_range_added_near_a_keep_stays_a_second_clear_of_it():
    """Touching the keep would merge into it: no block of its own, no grips."""
    assert with_range_at([(153.0, 1385.0)], 1390.0, 1628.0) == [(153.0, 1385.0), (1386.0, 1420.0)]
    assert with_range_at([(153.0, 1385.0)], 140.0, 1628.0) == [(110.0, 152.0), (153.0, 1385.0)]


def test_a_range_added_near_the_end_reaches_the_end(controller):
    assert with_range_at([(153.0, 1385.0)], 1620.0, 1628.44) == [(153.0, 1385.0), (1590.0, 1628.44)]


def test_a_skip_too_narrow_to_hold_a_range_offers_add_disabled(controller):
    keeps = [(0.0, 100.0), (101.5, 200.0)]
    assert with_range_at(keeps, 100.7, 200.0) == keeps
    give_values(controller, keep=((0.0, 100.0), (102.0, OUTRO_START)))
    made = Timeline(controller, mode="edit")
    made.set_file(NAME)
    made.resize(800, 68)
    assert not menu_actions(made.context_menu(made.x_for(101.0)))[ADD_HERE_TEXT].isEnabled()


def test_the_whole_file_kept_offers_no_menu(controller):
    """Nothing is stored to delete, and no skipped block to add into."""
    give_values(controller, keep=())
    made = Timeline(controller, mode="edit")
    made.set_file(NAME)
    made.resize(800, 68)
    assert made.context_menu(made.x_for(600.0)) is None


def test_the_compact_timeline_offers_no_menu(bare_compact):
    assert bare_compact.context_menu(bare_compact.x_for(600.0)) is None
    assert bare_compact.context_menu(bare_compact.x_for(1500.0)) is None


# --------------------------------------------------------------------------
# The header
# --------------------------------------------------------------------------

def test_the_header_names_the_file_its_duration_and_the_other_episodes(tab):
    assert tab.header_text() == "ep01.mkv · 27:08 · other episodes 23:38 – 27:08"


def test_the_header_shows_one_known_duration_once(controller):
    give_values(controller)
    for other in OTHERS:
        controller.entry(other).media.duration = 1418.0
    made = RangesTab(controller)
    made.set_file(NAME)
    settle()
    assert made.header_text() == "ep01.mkv · 27:08 · other episodes 23:38"


def test_the_header_drops_the_other_episodes_when_none_is_known(controller):
    give_values(controller)
    for other in OTHERS:
        controller.entry(other).media.duration = 0.0
    made = RangesTab(controller)
    made.set_file(NAME)
    settle()
    assert made.header_text() == "ep01.mkv · 27:08"


def test_the_header_is_the_stage_head_toolbar(controller):
    give_values(controller)
    stage = Stage(controller, evidence_tabs(controller))
    try:
        ranges_tab = stage.tabs()[2]
        assert isinstance(ranges_tab, RangesTab)
        stage.set_current(2)
        assert stage.current_toolbar() is ranges_tab.toolbar()
        assert ranges_tab.toolbar().parentWidget() is stage.head()
    finally:
        stage.deleteLater()


# --------------------------------------------------------------------------
# Compact mode
# --------------------------------------------------------------------------

@pytest.fixture
def compact(controller):
    give_values(controller, crop=True)
    made = Timeline(controller, mode="compact")
    made.resize(800, 68)
    made.show()
    made.set_file(NAME)
    settle()
    yield made
    made.close()
    made.deleteLater()


def test_compact_mode_draws_the_same_spans_without_grips(compact):
    assert [span.keep for span in compact.spans()] == [False, True, False]
    assert compact.grips() == []
    assert compact.height() == TIMELINE_HEIGHT == tokens.px(52) + tokens.px(16)


def test_compact_mode_drops_the_lane_label(compact, tab):
    assert tab.timeline.lane_label() == "speech"
    assert compact.lane_label() == ""


def test_compact_mode_marks_the_crop_samples(compact):
    assert compact.sample_marks() == [120.0, 600.0, 1200.0]


def test_a_tab_can_mark_its_own_times_and_hand_the_marks_back(compact, controller):
    """The Brightness tab marks its gallery tiles instead of the crop samples;
    None gives the crop samples back, and a refresh keeps whichever is set."""
    compact.set_marks([900.0, 300.0, 300.0])
    assert compact.sample_marks() == [300.0, 900.0]
    compact.refresh()
    assert compact.sample_marks() == [300.0, 900.0]
    compact.set_marks([])
    assert compact.sample_marks() == []
    compact.set_marks(None)
    assert compact.sample_marks() == [120.0, 600.0, 1200.0]


def test_compact_mode_is_read_only(compact, controller):
    calls = Calls(controller, "set_time_ranges")
    drag_grip(compact, INTRO_END, compact.x_for(300.0))
    assert calls.calls == []
    assert compact.spans()[1].start == pytest.approx(INTRO_END)


def test_a_compact_click_asks_for_a_seek_and_remembers_the_position(compact):
    seeks: list[float] = []
    compact.seek_requested.connect(seeks.append)
    click_at(compact, 900.0)
    assert seeks == [pytest.approx(900.0, abs=3.0)]
    assert compact.position() == pytest.approx(900.0, abs=3.0)


def test_a_compact_double_click_asks_for_nothing(compact):
    """Pinning a frame from the timeline went with the Brightness tab's pin
    tile (brightness-gallery spec, decision 5): a double-click is two clicks,
    each a seek, and nothing more."""
    seeks: list[float] = []
    compact.seek_requested.connect(seeks.append)
    double_click(compact, QPointF(compact.x_for(640.0), 26.0))
    assert not hasattr(compact, "pin_requested")
    assert all(seek == pytest.approx(640.0, abs=3.0) for seek in seeks)


@pytest.fixture
def laneless(controller):
    """Compact without its speech lane, as the Overview's Time ranges rows
    mount it (app/views/overview_ranges.py)."""
    give_values(controller, crop=True)
    made = Timeline(controller, mode="compact", lane=False)
    made.resize(800, 68)
    made.show()
    made.set_file(NAME)
    settle()
    yield made
    made.close()
    made.deleteLater()


def test_a_laneless_compact_timeline_is_the_track_alone(laneless, compact):
    """No lane: the track's own height, and everything the track draws is
    the compact timeline's -- spans, kinds, marks, the waveform."""
    assert laneless.height() == laneless.maximumHeight() == TRACK_HEIGHT == tokens.px(52)
    assert compact.height() == TIMELINE_HEIGHT                  # the default keeps its lane
    assert laneless.spans() == compact.spans()
    assert [span.kind for span in laneless.spans()] == ["intro", "", "outro"]
    assert laneless.grips() == []
    assert laneless.sample_marks() == compact.sample_marks() == [120.0, 600.0, 1200.0]
    laneless.set_marks([])
    assert laneless.sample_marks() == []
    assert laneless.envelope() == compact.envelope() != []


def test_a_laneless_timeline_shows_no_speech_warnings(laneless, compact):
    assert compact.warn_spans() == [WARN_SPEECH]
    assert laneless.warnings() == []
    assert laneless.warn_spans() == []


def test_a_laneless_timeline_never_runs_the_speech_in_skip_check(controller, monkeypatch):
    original = ranges_view.speech_in_skips
    calls: list[tuple] = []

    def counted(*args):
        calls.append(args)
        return original(*args)

    monkeypatch.setattr(ranges_view, "speech_in_skips", counted)
    give_values(controller)
    laneless = Timeline(controller, mode="compact", lane=False)
    laneless.resize(800, TRACK_HEIGHT)
    laneless.set_file(NAME)
    laneless.refresh()
    laneless.warnings()
    laneless.grab()
    assert calls == []
    with_lane = Timeline(controller, mode="compact")             # the same file, lane and all ...
    with_lane.resize(800, TIMELINE_HEIGHT)
    with_lane.set_file(NAME)
    with_lane.grab()
    assert len(calls) == 1                                       # ... is checked
    laneless.deleteLater()
    with_lane.deleteLater()


def test_a_laneless_track_fills_the_widget_to_its_bottom_edge(laneless):
    """No lane band under it: just above the bottom edge is still the keep
    span's fill, as it is just under the top edge."""
    image = laneless.grab().toImage()
    x = int(laneless.x_for(800.0))                       # inside the keep, clear of its labels
    top, bottom = image.pixelColor(x, 3), image.pixelColor(x, image.height() - 3)
    assert bottom == top
    assert bottom != QColor(tokens.PANEL)                # the keep's tint, not a bare lane


def test_the_editable_timeline_always_has_its_lane(controller):
    with pytest.raises(ValueError):
        Timeline(controller, mode="edit", lane=False)


def test_the_edit_timeline_ignores_clicks_away_from_a_grip(tab):
    seeks: list[float] = []
    tab.timeline.seek_requested.connect(seeks.append)
    click_at(tab.timeline, 900.0)
    assert seeks == []


# --------------------------------------------------------------------------
# The other two tabs mount it (ruling B5)
# --------------------------------------------------------------------------

def test_the_crop_tab_selects_the_nearest_sample_on_a_seek(controller):
    give_values(controller, crop=True)
    tabs = evidence_tabs(controller)
    crop_tab = tabs[0]
    assert isinstance(crop_tab, CropTab)
    crop_tab.page().resize(880, 620)
    crop_tab.set_file(NAME)
    crop_tab.timeline.resize(800, 68)
    settle()
    assert crop_tab.timeline.mode == "compact"
    click_at(crop_tab.timeline, 1100.0)
    settle()
    assert crop_tab.selected_index() == 2                     # 1200 s is nearest to 1100 s
    click_at(crop_tab.timeline, 300.0)
    settle()
    assert crop_tab.selected_index() == 0                     # 120 s


def test_the_crop_tab_keeps_marking_its_samples(controller):
    give_values(controller, crop=True)
    crop_tab = evidence_tabs(controller)[0]
    crop_tab.set_file(NAME)
    settle()
    assert crop_tab.timeline.sample_marks() == [120.0, 600.0, 1200.0]


def test_the_brightness_tab_marks_its_tiles_and_highlights_the_nearest_on_a_seek(controller):
    give_values(controller, crop=True)
    entry = controller.entry(NAME)
    entry.crop = Crop(288, 786, 1344, 55, Source.DETECTED)
    entry.evidence["lines"] = {"crop_box": [288, 786, 1344, 55], "seed": 1, "tried": 12,
                               "samples": [{"time": t, "boxes": [[10, 5, 100, 30]], "lines": 1}
                                           for t in (300.0, 900.0, 1500.0)]}
    brightness_tab = evidence_tabs(controller)[1]
    brightness_tab.page().resize(880, 620)
    brightness_tab.set_file(NAME)
    timeline = brightness_tab.timeline_slot()
    timeline.resize(800, 68)
    settle()
    assert timeline.sample_marks() == [300.0, 900.0, 1500.0]    # not the crop samples
    click_at(timeline, 1000.0)
    settle()
    assert brightness_tab.highlighted_tile().time == 900.0


def test_evidence_tabs_ends_with_the_real_time_ranges_tab(controller):
    tabs = evidence_tabs(controller)
    assert [tab.title for tab in tabs] == ["Crop", "Brightness", "Time ranges"]
    assert isinstance(tabs[2], RangesTab)
    assert all(isinstance(tab, StageTab) for tab in tabs)


def test_the_tab_follows_the_selected_file(controller):
    give_values(controller)
    give_values(controller, OTHERS[0], keep=((60.0, 600.0),), duration=1418.0)
    made = RangesTab(controller)
    made.set_file(NAME)
    settle()
    assert made.timeline.spans()[1].start == pytest.approx(INTRO_END)
    made.set_file(OTHERS[0])
    settle()
    assert made.current_file() == OTHERS[0]
    assert made.timeline.duration() == pytest.approx(1418.0)
    assert made.timeline.spans()[1].start == pytest.approx(60.0)
    made.set_file(None)
    settle()
    assert made.timeline.spans() == []
    assert made.inspector_panel().keep_rows() == []       # no file: nothing to keep
    assert made.header_text() == ""
    assert not made.page().isEnabled()


# --------------------------------------------------------------------------
# Filling the stage
# --------------------------------------------------------------------------

def test_the_track_grows_into_a_tall_stage_and_the_rest_of_the_page_centres(tab):
    """At 1440x900 the stage gives this page ~760 px for ~180 px of content,
    and the remainder was flat black below it. The track -- the thing being
    edited -- takes what it can use, and what is still left over is split
    above and below rather than all piled at the bottom."""
    page, timeline = tab.page(), tab.timeline

    page.resize(880, 200)                       # nothing to spare
    settle()
    assert timeline.height() == TIMELINE_HEIGHT

    page.resize(880, 760)                       # the real stage
    settle()
    assert timeline.height() == TIMELINE_MAX_HEIGHT
    assert timeline.height() > TIMELINE_HEIGHT
    above = timeline.y()
    below = page.height() - (tab.note.y() + tab.note.height())
    assert above > 2 * PAGE_MARGIN              # the content is not pinned to the top
    assert abs(above - below) <= 3              # ... it is centred


def test_the_compact_track_keeps_the_mockups_height(bare_compact):
    """Ruling B5's read-only timeline is a strip under another tab's stage,
    not the thing being edited: it never grows."""
    bare_compact.resize(800, 400)
    settle()
    assert bare_compact.height() == TIMELINE_HEIGHT
    assert bare_compact.maximumHeight() == TIMELINE_HEIGHT


# --------------------------------------------------------------------------
# The width the shell leaves the stage
# --------------------------------------------------------------------------

SCREEN_WIDTH = 1440                   # the screen this window is designed to open on
# What the shell leaves the stage there: the rail and the inspector are fixed
# tokens, so this is a plain subtraction and not a layout question.
STAGE_ROOM = SCREEN_WIDTH - tokens.RAIL_WIDTH - tokens.INSPECTOR_WIDTH


@pytest.mark.skipif(STAGE_ROOM < 400,
                    reason=f"at UI_SCALE {tokens.UI_SCALE} the rail and the inspector alone "
                           f"need a wider screen than {SCREEN_WIDTH} px")
def test_no_evidence_tab_asks_for_more_width_than_the_shell_can_give(controller):
    """None of the three tabs may set the window's minimum width.

    The stage head lays a tab's toolbar out beside the tab buttons and the
    page lays its own row of controls out, so an unbreakable row anywhere in
    a tab becomes a width the window cannot go under -- and at the UI scale
    the rail and the inspector already take 710 px of a 1440 px screen. A
    floor above what is left is not something the user can do anything
    about: they cannot make their screen wider. Each tab must fit what the
    shell gives it, by wrapping, paging or eliding.
    """
    give_values(controller, crop=True)
    # A full detection's worth of crop samples: the filmstrip is a row of
    # fixed-size thumbnails, so it is the page most likely to ask for a width
    # nobody has. (A handful of samples would fit anywhere and prove nothing.)
    controller.entry(NAME).evidence["crop"] = crop_evidence(
        times=tuple(60.0 * step for step in range(1, 13)))
    stage = Stage(controller, evidence_tabs(controller))
    try:
        stage.set_file(NAME)
        stage.resize(STAGE_ROOM, 700)
        stage.show()
        settle()
        for index, tab in enumerate(stage.tabs()):
            stage.set_current(index)
            settle()
            assert stage.minimumSizeHint().width() <= STAGE_ROOM, tab.title
            assert tab.page().minimumSizeHint().width() <= STAGE_ROOM, tab.title
            assert stage.head().minimumSizeHint().width() <= STAGE_ROOM, tab.title
    finally:
        stage.close()
        stage.deleteLater()


# --------------------------------------------------------------------------
# The UI scale
# --------------------------------------------------------------------------

# Run in a child process, once per scale: every constant in the three views is
# computed at import time from `tokens.UI_SCALE`, so a scale can only be
# changed before `app.theme.tokens` is imported. Reloading the modules in
# THIS process would leave every widget the session has already built holding
# the old numbers.
_SCALE_PROBE = """
import os
scale = float(os.environ["OCR_MANAGER_UI_SCALE"])

from app.theme import tokens
from app.views import brightness_view as b, crop_view as c, ranges_view as r
from core.project.model import MIN_CROP_SIDE

px = tokens.px
assert tokens.UI_SCALE == scale, tokens.UI_SCALE

# --- what is drawn grows, and grows together ---------------------------
assert r.TRACK_HEIGHT == px(52), r.TRACK_HEIGHT
assert r.LANE_HEIGHT == px(16), r.LANE_HEIGHT
assert r.TIMELINE_HEIGHT == r.TRACK_HEIGHT + r.LANE_HEIGHT
assert r.TRACK_MAX_HEIGHT == 3 * r.TRACK_HEIGHT
assert r.TIMELINE_MAX_HEIGHT == r.TRACK_MAX_HEIGHT + r.LANE_HEIGHT
assert (r.GRIP_WIDTH, r.GRIP_GRAB) == (px(5), px(7))
assert (r.MARK_HEIGHT, r.MARK_WIDTH) == (px(6), px(1))
assert (r.LABEL_PADDING_X, r.LABEL_PADDING_Y) == (px(5), px(3))
assert (r.SPEECH_TOP, r.SPEECH_HEIGHT) == (px(3), px(10))
assert r.SPEECH_TOP + r.SPEECH_HEIGHT <= r.LANE_HEIGHT     # the bar fits its lane

assert (c.CropCanvas.HANDLE_SIZE, c.CropCanvas.HANDLE_GRAB) == (px(7), px(13))
assert c.CropCanvas.HANDLE_GRAB > c.CropCanvas.HANDLE_SIZE  # ... still easier to hit
assert (c.SampleStrip.THUMB_WIDTH, c.SampleStrip.THUMB_HEIGHT) == (px(64), px(36))
assert c.SampleStrip.LABEL_WIDTH == px(46)
assert c.PAGE_MARGIN == px(12)
assert c.FOCUS_RING_WIDTH == 1.5 * scale         # a pen is not a whole pixel

assert (b.GLYPHS_MIN_HEIGHT, b.CAPTION_HEIGHT) == (px(24), px(18))
assert b.TILE_MIN_HEIGHT == b.GLYPHS_MIN_HEIGHT + b.CAPTION_HEIGHT
assert b.TILE_GAP == px(6)
assert (b.PLOT_HEIGHT, b.LEGEND_HEIGHT) == (px(64), px(16))
assert b.MARKER_Y + b.MARKER_RADIUS <= b.PLOT_HEIGHT       # the dot is on the plot
# The wheel's bounds are a measurement, not a size: 12 DEVICE pixels per
# strip pixel at every scale, a notch is x1.25, and the fit's margin is in
# strip pixels (tests/ui/test_brightness_view.py).
assert (b.MAX_DEVICE_ZOOM, b.WHEEL_STEP, b.FIT_MARGIN) == (12.0, 1.25, 6)

# --- what is STORED does not ------------------------------------------
assert c.CropCanvas.MIN_BOX == MIN_CROP_SIDE, c.CropCanvas.MIN_BOX
assert c.CropCanvas.MIN_MASK == 6                # video pixels, both of them
assert (r.SNAP_SECONDS, r.MIN_SPAN, r.ADD_RANGE_SECONDS) == (1, 1.0, 60.0)
assert c.NUDGE_SMALL == 1 and c.NUDGE_LARGE == 10
assert (b.MIN_T, b.MAX_T) == (100, 255)
assert c.CropCanvas.GRID_ALPHA == 0.45 and r.WAVE_ALPHA == 0.45   # alphas are not lengths
assert c.CropCanvas.GRID_DIVISIONS == 10 and b.GALLERY_SIZE == 6   # ... nor are counts

# --- and at 1.0 nothing moved at all -----------------------------------
if scale == 1.0:
    assert (r.TRACK_HEIGHT, r.TIMELINE_HEIGHT) == (52, 68)
    assert (b.TILE_MIN_HEIGHT, b.TILE_GAP) == (42, 6)
    assert c.CropCanvas.HANDLE_SIZE == 7
print("ok")
"""


@pytest.mark.parametrize("scale", ["1.0", "1.25", "2.0", "3.0"])
def test_the_three_views_are_drawn_at_the_ui_scale(scale):
    """Nothing in the evidence views may assume the default 1.25: every
    painted length is the mockup's own through `tokens.px`, and nothing that
    decides what gets STORED moves with it."""
    env = {**os.environ, "OCR_MANAGER_UI_SCALE": scale, "QT_QPA_PLATFORM": "offscreen"}
    result = subprocess.run([sys.executable, "-c", _SCALE_PROBE], cwd=str(REPO_ROOT),
                            env=env, capture_output=True, text=True, timeout=120, check=False)
    assert result.returncode == 0, f"stdout={result.stdout!r} stderr={result.stderr!r}"


# --------------------------------------------------------------------------
# Re-detect
# --------------------------------------------------------------------------

def ranges_jobs(fake_runner) -> int:
    return len(fake_runner.of_kind("ranges"))


def test_redetect_asks_first_when_the_ranges_are_the_users_own(tab, controller, fake_runner):
    controller.set_time_ranges(NAME, [("2:33", "23:05")])
    asked: list[tuple[str, str]] = []
    tab.confirm = lambda title, text: asked.append((title, text)) or True
    jobs = ranges_jobs(fake_runner)
    assert tab.panel.redetect_button.text() == REDETECT_TEXT and tab.panel.redetect_button.isEnabled()

    tab.panel.redetect_button.click()

    assert asked == [(REDETECT_TITLE, REDETECT_QUESTION.format(name=NAME))]
    assert controller.entry(NAME).time_ranges is None
    assert tab.status_text() == DETECTING_TEXT
    assert ranges_jobs(fake_runner) == jobs + 1
    assert controller.mass_undo() == ("redetect", 1)


def test_redetect_answered_no_changes_nothing(tab, controller, fake_runner):
    controller.set_time_ranges(NAME, [("2:33", "23:05")])
    tab.confirm = lambda title, text: False
    jobs = ranges_jobs(fake_runner)
    tab.panel.redetect_button.click()
    assert controller.entry(NAME).time_ranges.source == Source.MANUAL
    assert ranges_jobs(fake_runner) == jobs


def test_redetect_of_detected_ranges_asks_nothing(tab, controller):
    def ask(title, text):
        raise AssertionError("asked")
    tab.confirm = ask
    tab.panel.redetect_button.click()
    assert controller.entry(NAME).time_ranges is None


def test_redetect_needs_other_episodes_to_match_against(qapp, fake_runner, tmp_project):
    controller = ProjectController(fake_runner, save_debounce_ms=10)
    controller.open_folder(str(tmp_project([NAME])))
    controller.entry(NAME).media.duration = DURATION
    made = RangesTab(controller)
    made.set_file(NAME)
    assert not made.panel.redetect_button.isEnabled()
    made.page().deleteLater()
    controller.shutdown(timeout=0.5)
