"""The Overview's Crops and Brightness sections (app/views/overview_strips.py).

Nothing is decoded: strips are synthetic arrays delivered through
`fake_runner` exactly as a real `StripJob` would deliver them, so these tests
exercise the controller's `request_strips` / `strip` contract too. Evidence
is written straight into the entries, in the shapes
tests/ui/test_brightness_view.py uses, so `gallery_plan` yields the times.

The synthetic strip has a dark background and two blocks: the left one at
DIM_LEVEL (below THRESHOLD, so the OCR filter drops it) and the right one at
BRIGHT_LEVEL (kept). Sampling the rendered image a quarter and three
quarters of the way across tells a raw strip from a masked one.
"""
from __future__ import annotations

import random
from pathlib import Path

import numpy as np
import pytest
from PyQt6.QtCore import QPoint, Qt
from PyQt6.QtGui import QColor, QContextMenuEvent
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QApplication, QMenu

from app.controller import ProjectController
from app.theme import tokens
from app.views.overview_strips import (
    ANOTHER_TEXT,
    ANOTHER_TIP,
    COPY_BRIGHTNESS,
    NOTE_LOADING,
    NOTE_NO_CROP,
    NOTE_NO_SAMPLE,
    NOTE_UNREADABLE,
    PASTE_BRIGHTNESS,
    PASTE_BRIGHTNESS_TO,
    PASTE_NOTHING,
    SampleBook,
    StripList,
    candidate_times,
    render_strip,
    strip_lists,
    threshold_of,
)
from core.jobs.view_jobs import StripsResult
from core.project import Brightness, Crop, Source

NAMES = [f"ep{index:02d}.mkv" for index in range(1, 31)]
BOX = (288, 786, 1344, 53)
OTHER_BOX = (300, 800, 1300, 60)
TEXT_BOX = (20, 8, 200, 24)
# Gallery times: the four detector picks, then lines in time order (the
# gallery holds six: the picks plus 5.0 and 25.0).
TILE_TIMES = {"dark": 10.0, "bright": 20.0, "thin": 30.0, "two_line": 40.0}
LINE_TIMES = (5.0, 25.0, 61.0)
GALLERY = (10.0, 20.0, 30.0, 40.0, 5.0, 25.0)

STRIP_W, STRIP_H = 240, 40
BACKGROUND = 20
DIM_LEVEL = 150
BRIGHT_LEVEL = 240
THRESHOLD = 200


# --------------------------------------------------------------------------
# Synthetic strips and evidence
# --------------------------------------------------------------------------

def two_block_strip() -> np.ndarray:
    gray = np.full((STRIP_H, STRIP_W), BACKGROUND, dtype=np.uint8)
    gray[:, : STRIP_W // 2] = DIM_LEVEL
    gray[:, STRIP_W // 2:] = BRIGHT_LEVEL
    return np.repeat(gray[:, :, None], 3, axis=2)


def brightness_evidence(value: int = THRESHOLD, tiles=TILE_TIMES) -> dict:
    return {"value": value, "crop_box": list(BOX),
            "tiles": {kind: float(t) for kind, t in tiles.items()},
            "strips": [{"time": float(t), "boxes": [list(TEXT_BOX)], "lines": 1} for t in tiles.values()]}


def lines_evidence(times=LINE_TIMES) -> dict:
    return {"seed": 7, "tried": 24, "crop_box": list(BOX),
            "samples": [{"time": float(t), "boxes": [list(TEXT_BOX)], "lines": 1} for t in times]}


def give(controller, name: str, *, box=BOX, value: int | None = THRESHOLD, tiles=TILE_TIMES,
         lines=LINE_TIMES, source: Source = Source.DETECTED) -> None:
    entry = controller.entry(name)
    entry.crop = None if box is None else Crop(*box, source)
    entry.brightness = None if value is None else Brightness(value, source)
    entry.media.width, entry.media.height = 1920, 1080
    entry.evidence["brightness"] = brightness_evidence(value or THRESHOLD, tiles)
    if lines is None:
        entry.evidence.pop("lines", None)
    else:
        entry.evidence["lines"] = lines_evidence(lines)


def settle() -> None:
    for _ in range(3):
        QApplication.processEvents()


class FixedRng:
    """An rng whose `randrange(n)` is always `index % n`."""

    def __init__(self, index: int):
        self.index = index
        self.calls: list[int] = []

    def randrange(self, n: int) -> int:
        self.calls.append(n)
        return self.index % n


# --------------------------------------------------------------------------
# Fixtures
# --------------------------------------------------------------------------

@pytest.fixture
def controller(qapp, fake_runner, tmp_project):
    made = ProjectController(fake_runner, save_debounce_ms=10)
    made.open_folder(str(tmp_project(NAMES)))
    for name in NAMES:
        give(made, name)
    yield made
    made.shutdown(timeout=0.5)


def mount(controller, *, rng=None, active: bool = True, size=(900, 400)):
    crops, brightness = strip_lists(controller, rng=random.Random(0) if rng is None else rng)
    for section in (crops, brightness):
        section.resize(*size)
        section.show()
    settle()
    if active:
        for section in (crops, brightness):
            section.set_active(True)
        settle()
    return crops, brightness


@pytest.fixture
def sections(controller):
    crops, brightness = mount(controller)
    yield crops, brightness
    for section in (crops, brightness):
        section.close()
        section.deleteLater()


def strip_requests(fake_runner, name: str | None = None):
    return fake_runner.of_kind("strips", name)


def deliver(controller, fake_runner, name: str, strip=None) -> None:
    """Answer the newest strips job for `name` with the strip at the time it
    asked for (an empty result when `strip` is False)."""
    submission = fake_runner.last("strips", name)
    if fake_runner.ended(submission):
        return
    job = submission.job
    strips = {} if strip is False else {time: two_block_strip() if strip is None else strip
                                        for time in job.times}
    fake_runner.finish(submission, StripsResult(name, job.crop_box, strips))
    controller.drain_events()
    settle()


def level(image, fraction_x: float) -> int:
    """The red level of `image` `fraction_x` of the way across, mid-height."""
    return QColor(image.pixel(int(image.width() * fraction_x), image.height() // 2)).red()


# --------------------------------------------------------------------------
# Rows and requests
# --------------------------------------------------------------------------

def test_both_sections_have_one_row_per_file_with_a_strip_and_a_button(sections):
    crops, brightness = sections
    assert crops.kind == "crop" and brightness.kind == "brightness"
    assert crops.book is brightness.book
    for section in sections:
        assert section.row_names() == NAMES
        row = section.row(NAMES[0])
        assert row.content is section.view(NAMES[0])
        assert row.trailing is section.another_button(NAMES[0])
        assert row.trailing.text() == ANOTHER_TEXT
        assert row.trailing.toolTip() == ANOTHER_TIP


def test_a_kind_must_be_crop_or_brightness(controller):
    with pytest.raises(ValueError):
        StripList(controller, "ranges", SampleBook(controller))


def test_strips_are_requested_only_for_the_rows_in_view(sections, fake_runner):
    crops, _ = sections
    shown = crops.in_view()
    assert shown and shown == NAMES[:len(shown)] and len(shown) < len(NAMES)
    requested = [submission.job.file for submission in strip_requests(fake_runner)]
    assert sorted(requested) == sorted(shown)          # one job per file: the two sections share it
    for submission in strip_requests(fake_runner):
        job = submission.job
        assert job.crop_box == BOX
        assert len(job.times) == 1 and job.times[0] in GALLERY
        assert job.times[0] == crops.book.current(job.file)
    assert NAMES[-1] not in requested


def test_scrolling_down_requests_the_rows_that_came_into_view(sections, fake_runner):
    crops, _ = sections
    for section in sections:
        bar = section.scroll.verticalScrollBar()
        bar.setValue(bar.maximum())
    settle()
    requested = {submission.job.file for submission in strip_requests(fake_runner)}
    assert NAMES[-1] in requested
    assert NAMES[0] not in crops.in_view()


def test_an_inactive_section_requests_nothing(controller, fake_runner):
    crops, brightness = mount(controller, active=False)
    settle()
    assert strip_requests(fake_runner) == []
    assert crops.row_names() == [] and brightness.row_names() == []
    crops.close()
    brightness.close()


def test_a_section_requests_again_once_it_is_shown_again(controller, fake_runner):
    crops, brightness = mount(controller)
    brightness.close()
    crops.set_active(False)
    assert crops.in_view() == []
    for submission in strip_requests(fake_runner):        # the jobs were cancelled meanwhile
        fake_runner.finish(submission, None, event_type="cancelled")
    controller.drain_events()
    before = len(strip_requests(fake_runner))
    crops.set_active(True)
    settle()
    assert len(strip_requests(fake_runner)) > before
    crops.close()


# --------------------------------------------------------------------------
# Pixels
# --------------------------------------------------------------------------

def test_crops_show_the_raw_strip_and_brightness_masks_it_at_the_threshold(sections, controller, fake_runner):
    crops, brightness = sections
    deliver(controller, fake_runner, NAMES[0])
    raw, masked = crops.view(NAMES[0]).image(), brightness.view(NAMES[0]).image()
    assert raw is not None and masked is not None
    assert level(raw, 0.25) == DIM_LEVEL and level(raw, 0.75) == BRIGHT_LEVEL
    assert level(masked, 0.25) == 0 and level(masked, 0.75) == BRIGHT_LEVEL
    assert brightness.view(NAMES[0]).threshold() == THRESHOLD
    assert crops.view(NAMES[0]).threshold() is None


def test_the_strip_fits_the_row_height_keeping_its_aspect(sections, controller, fake_runner):
    crops, _ = sections
    deliver(controller, fake_runner, NAMES[0])
    view = crops.view(NAMES[0])
    image = view.image()
    assert image.height() <= view.height() and image.width() <= view.width()
    assert abs(image.width() / image.height() - STRIP_W / STRIP_H) < 0.1
    assert image.height() == view.height() or image.width() == view.width()


def test_render_masks_at_full_resolution_before_downscaling():
    strip = np.zeros((40, 400, 3), dtype=np.uint8)
    strip[:, ::2] = 255                         # one-pixel stripes: a downscale first would blend them to ~127
    image = render_strip(strip, 200, 100, 10)
    assert image.width() == 100 and image.height() == 10
    assert 100 < QColor(image.pixel(50, 5)).red() < 160      # stripes kept, then averaged
    assert render_strip(strip, None, 0, 10) is None


def test_a_rendered_strip_is_kept_across_repaints(sections, controller, fake_runner):
    _, brightness = sections
    deliver(controller, fake_runner, NAMES[0])
    view = brightness.view(NAMES[0])
    view.image()
    count = view.render_count
    view.repaint()
    view.image()
    assert view.render_count == count


def test_changing_the_brightness_re_renders_without_a_new_request(sections, controller, fake_runner):
    _, brightness = sections
    deliver(controller, fake_runner, NAMES[0])
    before = len(strip_requests(fake_runner, NAMES[0]))
    assert level(brightness.view(NAMES[0]).image(), 0.25) == 0
    controller.set_brightness(NAMES[0], 100)
    controller.drain_events()
    settle()
    assert brightness.view(NAMES[0]).threshold() == 100
    assert level(brightness.view(NAMES[0]).image(), 0.25) == DIM_LEVEL
    assert len(strip_requests(fake_runner, NAMES[0])) == before
    assert brightness.row(NAMES[0]).caption() == "100 · set by you"


def test_a_threshold_falls_back_to_the_detectors_value_then_the_default(controller):
    entry = controller.entry(NAMES[0])
    entry.brightness = None
    entry.evidence["brightness"]["value"] = 187
    assert threshold_of(entry) == 187
    del entry.evidence["brightness"]
    assert threshold_of(entry) == 230


def test_a_row_scrolled_out_of_view_lets_go_of_its_pixels(sections, controller, fake_runner):
    crops, _ = sections
    deliver(controller, fake_runner, NAMES[0])
    assert crops.view(NAMES[0]).has_pixels()
    bar = crops.scroll.verticalScrollBar()
    bar.setValue(bar.maximum())
    settle()
    assert not crops.view(NAMES[0]).has_pixels()
    bar.setValue(0)
    settle()
    assert crops.view(NAMES[0]).has_pixels()                     # back from the book, no new job
    assert len(strip_requests(fake_runner, NAMES[0])) == 1


def test_the_book_keeps_strips_after_the_controller_forgot_them(sections, controller, fake_runner):
    crops, _ = sections
    deliver(controller, fake_runner, NAMES[0])
    controller._frames.clear()                                   # the shared frame cache moved on
    bar = crops.scroll.verticalScrollBar()
    bar.setValue(bar.maximum())
    settle()
    bar.setValue(0)
    settle()
    assert crops.view(NAMES[0]).has_pixels()
    assert len(strip_requests(fake_runner, NAMES[0])) == 1


def test_the_books_strip_cache_is_bounded(controller, fake_runner):
    book = SampleBook(controller, random.Random(0), max_entries=2)
    for name in NAMES[:3]:
        controller.request_strips(name, BOX, [10.0])
        deliver(controller, fake_runner, name)
        assert book.strip(name, BOX, 10.0) is not None
    assert book.strips_held() == 2
    book.max_entries, book.max_bytes = 10, two_block_strip().nbytes   # one strip's worth of bytes
    controller.request_strips(NAMES[3], BOX, [10.0])
    deliver(controller, fake_runner, NAMES[3])
    book.strip(NAMES[3], BOX, 10.0)
    assert book.strips_held() == 1 and book.bytes_held() == two_block_strip().nbytes


# --------------------------------------------------------------------------
# Samples
# --------------------------------------------------------------------------

def test_another_sample_moves_both_sections_and_requests_the_new_time(sections, controller, fake_runner):
    crops, _ = sections
    deliver(controller, fake_runner, NAMES[0])
    book = crops.book
    first = book.current(NAMES[0])
    candidates = book.candidates(NAMES[0])
    assert candidates == GALLERY
    QTest.mouseClick(crops.another_button(NAMES[0]), Qt.MouseButton.LeftButton)
    settle()
    second = book.current(NAMES[0])
    assert second == candidates[(candidates.index(first) + 1) % len(candidates)]
    assert fake_runner.last("strips", NAMES[0]).job.times == (second,)
    for section in sections:
        assert section.view(NAMES[0]).note() == NOTE_LOADING
    deliver(controller, fake_runner, NAMES[0])
    for section in sections:
        assert section.view(NAMES[0]).key() == (BOX, second)


def test_another_sample_from_the_brightness_section_moves_the_crops_row_too(sections, controller, fake_runner):
    crops, brightness = sections
    first = crops.book.current(NAMES[1])
    QTest.mouseClick(brightness.another_button(NAMES[1]), Qt.MouseButton.LeftButton)
    settle()
    assert crops.book.current(NAMES[1]) != first
    deliver(controller, fake_runner, NAMES[1])
    assert crops.view(NAMES[1]).key() == brightness.view(NAMES[1]).key() == (BOX, crops.book.current(NAMES[1]))


def test_another_sample_is_disabled_with_a_single_candidate(controller, fake_runner):
    give(controller, NAMES[0], tiles={"dark": 10.0}, lines=None)
    crops, brightness = mount(controller)
    for section in (crops, brightness):
        assert section.book.candidates(NAMES[0]) == (10.0,)
        assert not section.another_button(NAMES[0]).isEnabled()
        assert section.another_button(NAMES[1]).isEnabled()
        section.close()


def test_the_first_sample_comes_from_the_rng(controller):
    picks = []
    for index in (1, 3):
        rng = FixedRng(index)
        crops, brightness = mount(controller, rng=rng)
        picks.append(crops.book.current(NAMES[0]))
        assert picks[-1] == GALLERY[index]
        assert rng.calls[0] == len(GALLERY)
        crops.close()
        brightness.close()
    assert picks[0] != picks[1]


def test_a_seeded_rng_picks_what_it_says(controller):
    crops, brightness = mount(controller, rng=random.Random(5))
    assert crops.book.current(NAMES[0]) == GALLERY[random.Random(5).randrange(len(GALLERY))]
    crops.close()
    brightness.close()


def test_the_sample_stays_put_across_refreshes(sections, controller):
    crops, _ = sections
    first = {name: crops.book.current(name) for name in NAMES}
    controller.file_changed.emit(NAMES[0])
    controller.folder_changed.emit()
    controller.set_brightness(NAMES[2], 150)
    controller.drain_events()
    entry = controller.entry(NAMES[3])
    entry.evidence["lines"] = lines_evidence((5.0, 25.0, 61.0, 70.0))      # new lines, same gallery head
    controller.file_changed.emit(NAMES[3])
    settle()
    assert {name: crops.book.current(name) for name in NAMES} == first


def test_a_sample_that_is_no_longer_a_candidate_is_replaced(controller):
    crops, brightness = mount(controller, rng=FixedRng(4))          # 5.0, a line
    assert crops.book.current(NAMES[0]) == 5.0
    entry = controller.entry(NAMES[0])
    entry.evidence["lines"] = lines_evidence((7.0, 61.0))
    controller.file_changed.emit(NAMES[0])
    settle()
    assert crops.book.current(NAMES[0]) in candidate_times(entry, BOX)
    assert crops.book.current(NAMES[0]) != 5.0
    crops.close()
    brightness.close()


def test_without_a_gallery_the_kept_crop_samples_stand_in_then_the_sample_time(controller):
    entry = controller.entry(NAMES[0])
    del entry.evidence["brightness"], entry.evidence["lines"]
    entry.evidence["crop"] = {"samples": [{"time": 3.0, "boxes": [], "kept": False},
                                          {"time": 7.0, "boxes": [[10, 10, 50, 20]], "kept": True},
                                          {"time": 9.0, "boxes": [[10, 10, 50, 20]], "kept": True}]}
    assert candidate_times(entry, BOX) == (7.0, 9.0)
    del entry.evidence["crop"]
    entry.sample_time = 12.5
    assert candidate_times(entry, BOX) == (12.5,)
    entry.sample_time = None
    assert candidate_times(entry, BOX) == ()
    assert candidate_times(controller.entry(NAMES[1]), None) == ()


def test_a_new_crop_box_shows_the_strip_of_the_new_box(sections, controller, fake_runner):
    crops, _ = sections
    deliver(controller, fake_runner, NAMES[0])
    controller.set_crop(NAMES[0], OTHER_BOX)
    controller.drain_events()
    settle()
    # The evidence was measured on the old box: the gallery is gone, and with
    # no crop samples or sample time there is nothing to show.
    assert crops.view(NAMES[0]).note() == NOTE_NO_SAMPLE
    entry = controller.entry(NAMES[0])
    entry.evidence["lines"] = dict(lines_evidence(), crop_box=list(OTHER_BOX))
    controller.file_changed.emit(NAMES[0])
    settle()
    assert fake_runner.last("strips", NAMES[0]).job.crop_box == OTHER_BOX
    assert crops.book.box(NAMES[0]) == OTHER_BOX


# --------------------------------------------------------------------------
# Notes and captions
# --------------------------------------------------------------------------

def test_a_file_without_a_crop_says_so_and_requests_nothing(controller, fake_runner):
    give(controller, NAMES[0], box=None)
    crops, brightness = mount(controller)
    for section in (crops, brightness):
        assert section.view(NAMES[0]).note() == NOTE_NO_CROP
        assert not section.another_button(NAMES[0]).isEnabled()
        section.close()
    assert strip_requests(fake_runner, NAMES[0]) == []
    assert strip_requests(fake_runner, NAMES[1]) != []


def test_a_strip_that_could_not_be_read_says_so(sections, controller, fake_runner):
    deliver(controller, fake_runner, NAMES[0], strip=False)          # came back without it
    deliver(controller, fake_runner, NAMES[1])
    for section in sections:
        assert section.view(NAMES[0]).note() == NOTE_UNREADABLE
        assert section.view(NAMES[1]).has_pixels()


def test_a_waiting_row_says_loading(sections):
    for section in sections:
        assert section.view(NAMES[0]).note() == NOTE_LOADING


def test_captions_name_the_value_and_who_set_it(sections, controller):
    crops, brightness = sections
    assert crops.row(NAMES[0]).caption() == "288, 786 · 1344 × 53 · detected"
    assert brightness.row(NAMES[0]).caption() == f"{THRESHOLD} · detected"
    assert crops.row(NAMES[0]).caption_label.property("tone") == ""
    controller.set_crop(NAMES[1], OTHER_BOX)
    controller.drain_events()
    settle()
    assert crops.row(NAMES[1]).caption() == "300, 800 · 1300 × 60 · set by you"


def test_a_blocking_flag_warns_in_the_caption(controller):
    entry = controller.entry(NAMES[0])
    entry.flags["crop"] = "disagree"
    entry.flags["brightness"] = "unstable"
    crops, brightness = mount(controller)
    assert crops.row(NAMES[0]).caption_label.property("tone") == "warn"
    assert brightness.row(NAMES[0]).caption_label.property("tone") == "warn"
    assert crops.row(NAMES[1]).caption_label.property("tone") == ""
    crops.close()
    brightness.close()


def test_a_file_with_no_brightness_says_what_it_is_shown_at(controller):
    give(controller, NAMES[0], value=None)
    del controller.entry(NAMES[0]).evidence["brightness"]["value"]
    crops, brightness = mount(controller)
    assert brightness.row(NAMES[0]).caption() == "not set · shown at 230"
    crops.close()
    brightness.close()


def test_a_skipped_file_dims_its_strip(sections, controller):
    controller.set_skipped(NAMES[0], True)
    controller.drain_events()
    for section in sections:
        assert section.view(NAMES[0])._dimmed is True
        assert section.view(NAMES[1])._dimmed is False


def test_a_removed_file_leaves_both_sections_and_the_book(sections, controller, fake_runner):
    crops, _ = sections
    deliver(controller, fake_runner, NAMES[0])
    assert crops.book.strips_held() == 1
    (Path(controller.project.path) / NAMES[0]).unlink()
    controller._on_folder_settled()                       # what the folder watcher does once it settles
    settle()
    for section in sections:
        assert NAMES[0] not in section.row_names() and section.view(NAMES[0]) is None
    assert crops.book.current(NAMES[0]) is None and crops.book.strips_held() == 0


# --------------------------------------------------------------------------
# Centred
# --------------------------------------------------------------------------

def painted_gaps(view) -> tuple[int, int]:
    """How many columns of plain ground `view` paints left and right of
    whatever it draws (its strip, or its note), judged across the middle
    half of its height."""
    image = view.grab().toImage()
    ground = QColor(tokens.PANEL2).red()
    rows = range(image.height() // 4, 3 * image.height() // 4)
    columns = [x for x in range(image.width())
               if any(abs(QColor(image.pixel(x, y)).red() - ground) > 8 for y in rows)]
    assert columns, "nothing painted"
    return columns[0], image.width() - 1 - columns[-1]


def test_a_strip_narrower_than_its_row_is_centred(sections, controller, fake_runner):
    deliver(controller, fake_runner, NAMES[0])
    for section in sections:
        view = section.view(NAMES[0])
        assert view.image().width() < view.width() - 40           # room either side to centre it in
        left, right = painted_gaps(view)
        assert left > 10 and abs(left - right) <= 1


def test_a_note_is_centred(sections):
    crops, _ = sections
    view = crops.view(NAMES[0])
    assert view.note() == NOTE_LOADING
    left, right = painted_gaps(view)
    assert left > 10 and abs(left - right) <= 3


# --------------------------------------------------------------------------
# Copying and pasting a brightness
# --------------------------------------------------------------------------

def menu_actions(section, name: str):
    """(copy, paste): the actions of `name`'s menu."""
    menu = section.context_menu(name)
    copy, paste = [action for action in menu.actions() if not action.isSeparator()]
    return copy, paste


def test_only_the_brightness_section_selects_rows_and_has_a_menu(sections):
    crops, brightness = sections
    assert brightness.is_selectable() and not crops.is_selectable()
    assert crops.context_menu(NAMES[0]) is None


def test_right_clicking_a_brightness_row_shows_its_menu(sections, monkeypatch):
    _, brightness = sections
    shown: list[list[str]] = []
    monkeypatch.setattr(QMenu, "exec", lambda menu, *_args: shown.append([a.text() for a in menu.actions()]))
    QApplication.clipboard().setText("")
    row = brightness.row(NAMES[2])
    QApplication.sendEvent(row, QContextMenuEvent(QContextMenuEvent.Reason.Mouse, QPoint(5, 5),
                                                  row.mapToGlobal(QPoint(5, 5))))
    assert shown == [[COPY_BRIGHTNESS.format(value=THRESHOLD), PASTE_NOTHING]]
    assert brightness.selection() == [NAMES[2]]


def test_copy_puts_the_brightness_the_row_shows_on_the_clipboard(sections, controller):
    _, brightness = sections
    controller.set_brightness(NAMES[3], 187)
    give(controller, NAMES[4], value=None)                # none stored: shown at the detector's
    controller.drain_events()
    settle()
    copy, _paste = menu_actions(brightness, NAMES[3])
    assert copy.text() == COPY_BRIGHTNESS.format(value=187) == "Copy brightness (187)"
    copy.trigger()
    assert QApplication.clipboard().text() == "187"
    copy, _paste = menu_actions(brightness, NAMES[4])
    copy.trigger()
    assert QApplication.clipboard().text() == str(THRESHOLD)


def test_paste_sets_the_value_on_every_selected_file_and_reloads_their_images(sections, controller, fake_runner):
    _, brightness = sections
    for name in NAMES[:3]:
        deliver(controller, fake_runner, name)
    QApplication.clipboard().setText("100")
    brightness.set_selection(NAMES[1:3])
    _copy, paste = menu_actions(brightness, NAMES[1])
    assert paste.isEnabled()
    assert paste.text() == PASTE_BRIGHTNESS_TO.format(value=100, n=2) == "Paste brightness 100 to 2 files"
    paste.trigger()
    controller.drain_events()
    settle()
    for name in NAMES[1:3]:
        assert controller.entry(name).brightness == Brightness(100, Source.MANUAL)
        assert brightness.view(name).threshold() == 100
        assert level(brightness.view(name).image(), 0.25) == DIM_LEVEL      # the dim block is kept now
        assert brightness.row(name).caption() == "100 · set by you"
    assert controller.entry(NAMES[0]).brightness == Brightness(THRESHOLD, Source.DETECTED)
    assert level(brightness.view(NAMES[0]).image(), 0.25) == 0
    assert brightness.selection() == NAMES[1:3]                            # kept, for another paste


def test_paste_on_a_row_outside_the_selection_writes_that_file_only(sections, controller):
    _, brightness = sections
    QApplication.clipboard().setText("185")
    brightness.set_selection([NAMES[1]])
    _copy, paste = menu_actions(brightness, NAMES[4])
    assert paste.text() == PASTE_BRIGHTNESS.format(value=185) == "Paste brightness 185"
    paste.trigger()
    assert controller.entry(NAMES[4]).brightness == Brightness(185, Source.MANUAL)
    assert controller.entry(NAMES[1]).brightness == Brightness(THRESHOLD, Source.DETECTED)


@pytest.mark.parametrize("text", ["", "bright", "99", "256", "12.5", "-200"])
def test_paste_is_disabled_without_a_brightness_on_the_clipboard(sections, text):
    _, brightness = sections
    QApplication.clipboard().setText(text)
    _copy, paste = menu_actions(brightness, NAMES[0])
    assert paste.text() == PASTE_NOTHING == "Paste brightness"
    assert not paste.isEnabled()


def test_paste_takes_a_number_with_spaces_around_it(sections):
    _, brightness = sections
    QApplication.clipboard().setText(" 230\n")
    _copy, paste = menu_actions(brightness, NAMES[0])
    assert paste.isEnabled() and paste.text() == PASTE_BRIGHTNESS.format(value=230)


def test_a_paste_skips_a_file_that_left_the_folder_while_the_menu_was_open(sections, controller):
    _, brightness = sections
    QApplication.clipboard().setText("185")
    brightness.set_selection(NAMES[1:3])
    _copy, paste = menu_actions(brightness, NAMES[1])
    (Path(controller.project.path) / NAMES[1]).unlink()
    controller._on_folder_settled()
    settle()
    paste.trigger()
    assert controller.entry(NAMES[2]).brightness == Brightness(185, Source.MANUAL)
