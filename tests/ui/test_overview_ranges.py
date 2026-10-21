"""The Overview's Time ranges section (app/views/overview_ranges.py): one
lane-less compact timeline per file, captioned with its keep spans.

Nothing is decoded: every value and every piece of evidence is built here,
on the numbers tests/ui/test_ranges_view.py uses -- a 27:08 episode with a
0:00-2:33 intro block and a 23:05-27:08 outro block.
"""
from __future__ import annotations

import time

import pytest
from PyQt6.QtCore import Qt
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QApplication

from app.controller import ProjectController
from app.views import ranges_view
from app.views.overview_ranges import (
    DETECTING_CAPTION,
    NO_DURATION_CAPTION,
    UNREADABLE_CAPTION,
    WHOLE_FILE_CAPTION,
    RangesList,
)
from app.views.ranges_view import TRACK_HEIGHT, Timeline
from core.project import Source, TimeRange, TimeRanges

DURATION = 1628.44                     # 27:08, as a real file has it: frames / fps
INTRO_END = 153.0                      # 2:33
OUTRO_START = 1385.0                   # 23:05
SPEECH = [(200.0, 260.0), (1400.0, 1455.0)]       # the second inside the outro block

DETECTED = "ep01.mkv"                  # 2:33-23:05, detected
MANUAL = "ep02.mkv"                    # two ranges the user set
WHOLE = "ep03.mkv"                     # nothing stored
IMPORTED = "ep04.mkv"
UNREADABLE = "ep05.mkv"                # a stored range that ends before it starts
UNSCANNED = "ep06.mkv"                 # no duration yet
NAMES = [DETECTED, MANUAL, WHOLE, IMPORTED, UNREADABLE, UNSCANNED]


def blocks() -> list[dict]:
    return [{"start_sec": 0.0, "end_sec": INTRO_END, "kind": "intro",
             "matched_files": 5, "score": 0.98},
            {"start_sec": OUTRO_START, "end_sec": DURATION, "kind": "outro",
             "matched_files": 5, "score": 0.96}]


def envelope(bins: int = 600) -> list[float]:
    return [round(0.2 + 0.8 * abs(((index % 40) / 20.0) - 1.0), 4) for index in range(bins)]


def give(entry, ranges=None, source=Source.DETECTED, *, duration: float = DURATION) -> None:
    """`ranges`: (start, end) stored texts, None for no stored value."""
    entry.media.duration = duration
    entry.time_ranges = (None if ranges is None else
                         TimeRanges([TimeRange(start, end) for start, end in ranges], source))
    entry.evidence["ranges"] = {"blocks": blocks(), "duration": duration}
    entry.evidence["audio"] = {"envelope": envelope(), "speech": [[s, e] for s, e in SPEECH],
                               "duration": duration}
    entry.evidence["crop"] = {"frame_size": [1920, 1080],
                              "samples": [{"time": t, "kept": True, "lines": 1,
                                           "boxes": [[288, 784, 1344, 55]]} for t in (120.0, 600.0)]}


def settle() -> None:
    QApplication.processEvents()
    QApplication.processEvents()


@pytest.fixture
def controller(qapp, fake_runner, tmp_project):
    made = ProjectController(fake_runner, save_debounce_ms=10)
    made.open_folder(str(tmp_project(NAMES)))
    give(made.entry(DETECTED), [("2:33", "23:05")])
    give(made.entry(MANUAL), [("2:33", "10:00"), ("11:40", None)], Source.MANUAL)
    give(made.entry(WHOLE))
    give(made.entry(IMPORTED), [(None, "23:05")], Source.IMPORTED)
    give(made.entry(UNREADABLE), [("10:00", "2:00")])
    give(made.entry(UNSCANNED), [("2:33", "23:05")], duration=0.0)
    made.entry(UNSCANNED).evidence.pop("ranges")          # nothing measured a duration either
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


def caption(section, name: str) -> tuple[str, str]:
    row = section.row(name)
    return row.caption(), row.caption_label.property("tone")


def test_one_row_per_file_in_order_each_a_laneless_compact_timeline(section):
    assert section.row_names() == NAMES
    for name in NAMES:
        timeline = section.timeline(name)
        assert isinstance(timeline, Timeline)
        assert timeline is section.row(name).content
        assert timeline.mode == "compact" and timeline.lane is False
        assert timeline.height() == TRACK_HEIGHT


def test_each_row_draws_its_own_files_keep_and_skip_spans(section):
    detected = [(span.start, span.end, span.keep, span.kind)
                for span in section.timeline(DETECTED).spans()]
    assert detected == [(0.0, INTRO_END, False, "intro"),
                        (INTRO_END, OUTRO_START, True, ""),
                        (OUTRO_START, DURATION, False, "outro")]
    manual = [(span.start, span.end, span.keep) for span in section.timeline(MANUAL).spans()]
    assert manual == [(0.0, INTRO_END, False), (INTRO_END, 600.0, True),
                      (600.0, 700.0, False), (700.0, DURATION, True)]
    assert [(span.start, span.end, span.keep) for span in section.timeline(WHOLE).spans()] \
        == [(0.0, DURATION, True)]
    assert section.timeline(UNSCANNED).spans() == []


def test_rows_tick_no_crop_samples_and_draw_no_speech_warnings(section):
    """The crop samples say where the Crop tab looked, and the speech check
    is the Time ranges tab's: neither is drawn in the overview."""
    timeline = section.timeline(DETECTED)
    assert timeline.speech_segments()                       # the speech is there ...
    assert timeline.warnings() == [] and timeline.warn_spans() == []   # ... and never checked
    assert all(section.timeline(name).sample_marks() == [] for name in NAMES)


def test_building_and_painting_the_rows_runs_no_speech_in_skip_check(controller, monkeypatch):
    calls: list[tuple] = []
    original = ranges_view.speech_in_skips

    def counted(*args):
        calls.append(args)
        return original(*args)

    monkeypatch.setattr(ranges_view, "speech_in_skips", counted)
    made = RangesList(controller)
    made.resize(1100, 600)
    made.show()
    made.set_active(True)
    settle()
    for name in NAMES:
        made.timeline(name).grab()
    assert calls == []
    made.close()
    made.deleteLater()


def test_a_detected_rows_caption_is_its_keep_span_alone(section):
    assert caption(section, DETECTED) == ("2:33–23:05", "")


def test_a_manual_rows_caption_lists_its_keeps_and_says_who_set_them(section):
    assert caption(section, MANUAL) == ("2:33–10:00 · 11:40–27:08 · set by you", "")


def test_an_imported_rows_caption_says_so(section):
    assert caption(section, IMPORTED) == ("0:00–23:05 · imported", "")


def test_a_row_with_nothing_stored_reads_whole_file(section, controller, fake_runner):
    assert caption(section, WHOLE) == (DETECTING_CAPTION, "")        # the folder's analysis is still out
    fake_runner.finish(fake_runner.last("ranges"), None, event_type="cancelled")
    controller.drain_events()
    settle()
    assert caption(section, WHOLE) == (WHOLE_FILE_CAPTION, "")
    assert WHOLE_FILE_CAPTION == "whole file"


def test_an_unreadable_stored_range_is_named_in_warn_tone(section):
    assert section.timeline(UNREADABLE).unreadable() == ["10:00 → 2:00"]
    assert caption(section, UNREADABLE) == (UNREADABLE_CAPTION.format(values="10:00 → 2:00"), "warn")


def test_a_row_without_a_duration_says_it_is_not_scanned_yet(section):
    assert caption(section, UNSCANNED) == (NO_DURATION_CAPTION, "")


def test_editing_a_files_ranges_updates_its_row(section, controller):
    controller.set_time_ranges(DETECTED, [("1:00", "20:00")])
    controller.drain_events()
    settle()
    spans = section.timeline(DETECTED).spans()
    assert [(span.start, span.end) for span in spans if span.keep] == [(60.0, 1200.0)]
    assert caption(section, DETECTED) == ("1:00–20:00 · set by you", "")
    controller.set_time_ranges(DETECTED, None)                  # "use whole file"
    controller.drain_events()
    settle()
    assert caption(section, DETECTED) == ("whole file · set by you", "")
    assert caption(section, MANUAL) == ("2:33–10:00 · 11:40–27:08 · set by you", "")   # untouched


def test_clicking_a_row_asks_for_its_file(section):
    clicked: list[str] = []
    section.file_clicked.connect(clicked.append)
    QTest.mouseClick(section.row(MANUAL).content, Qt.MouseButton.LeftButton)
    assert clicked == [MANUAL]


def test_a_click_on_a_row_seeks_nothing(section):
    """The track is the row's picture, not a control: the press goes to the
    row, so the timeline neither seeks nor marks a position."""
    timeline = section.timeline(DETECTED)
    seeks: list[float] = []
    timeline.seek_requested.connect(seeks.append)
    QTest.mouseClick(timeline, Qt.MouseButton.LeftButton)
    assert seeks == [] and timeline.position() is None


# --------------------------------------------------------------------------
# A real folder's worth
# --------------------------------------------------------------------------

FOLDER_SIZE = 540
REBUILD_BUDGET = 2.0                   # seconds; measured ~0.3 s for the first build


@pytest.mark.timing
def test_a_folder_of_540_files_builds_well_inside_its_budget(qapp, fake_runner, tmp_project):
    names = [f"ep{index:03d}.mkv" for index in range(1, FOLDER_SIZE + 1)]
    controller = ProjectController(fake_runner, save_debounce_ms=10)
    controller.open_folder(str(tmp_project(names)))
    for name in names:
        give(controller.entry(name), [("2:33", "23:05")])
    made = RangesList(controller)
    made.resize(1100, 700)
    made.show()
    settle()
    try:
        started = time.perf_counter()
        made.set_active(True)
        settle()
        built = time.perf_counter() - started
        started = time.perf_counter()
        made.rebuild()
        rebuilt = time.perf_counter() - started
        assert made.row_names() == names
        assert made.row(names[-1]).caption() == "2:33–23:05"
        assert built < REBUILD_BUDGET, f"first build took {built:.2f} s"
        assert rebuilt < REBUILD_BUDGET, f"rebuild took {rebuilt:.2f} s"
    finally:
        made.close()
        made.deleteLater()
        controller.shutdown(timeout=0.5)
