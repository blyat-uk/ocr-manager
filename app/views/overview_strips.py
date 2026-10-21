"""The Overview's Crops and Brightness sections: every file's crop, and that
crop masked at the file's brightness threshold, one row per file -- so a
folder of 540 episodes is checked by scrolling once, not by opening each
file's Crop and Brightness tabs in turn.

One strip per file serves both sections
    What the user needs to see for a crop is exactly what is cropped, and
    for a brightness exactly what the OCR pass keeps of it. Both are the same
    OCR-exact strip (`controller.request_strips` / `strip`, keyed by the
    file's crop box): raw in the Crops section, put through the OCR pass's own
    brightness filter (`app.masking.mask`) in the Brightness section. Every
    processed file's view cache already holds those strips losslessly, at the
    Brightness tab's gallery times, so a row costs a disk read on the CPU
    lane -- no decode, no GPU, nothing in the activity strip.

Which moment: the `SampleBook`
    A file's candidate times are the Brightness tab's own gallery
    (`brightness_view.gallery_plan`, which already keeps only evidence
    measured on the file's current crop). Without one -- a file whose lines
    were never drawn and whose brightness was never measured -- the kept
    crop-sample times stand in, then `entry.sample_time`; those are not in
    the strip cache, so such a row costs a decode, once. Nothing else is
    ever asked for: any other time would decode video, and the next cache
    warm would delete it again (`core.jobs.view_cache.FileViewCache.trim`).

    The first sample a file shows is a random candidate, because a fixed one
    (say, always the detector's darkest pick) would make the overview a
    page of the same kind of frame. "↻" moves to the next candidate, for the
    sample that turned out to be an empty background. The book is shared by
    both sections and says when a file's sample changed (`changed`), so the
    Crops row and the Brightness row of a file always show the same moment.
    A refresh keeps the sample on screen as long as it is still a candidate:
    the picture does not jump on every unrelated edit.

What it costs
    - Strips are requested only for the rows in view (plus half a viewport
      either side, `OverviewList.rows_shown`), and for a row in view whose
      sample or crop box changed -- never for the folder. Nothing here calls
      `controller.set_view_file` (it cancels other files' view jobs) or the
      folder-wide `counts()` / `startable_files()`.
    - The book keeps the strips it fetched in its own small LRU
      (STRIP_CACHE_ENTRIES / STRIP_CACHE_BYTES), so scrolling back is instant
      even after the controller's frame cache, which every review view
      shares, has moved on.
    - A row renders its strip when it is painted, downscaled with
      cv2.INTER_AREA to the device pixels it is drawn at, and keeps that one
      QImage per (box, time, threshold, size): scrolling and repainting do
      not redo it. Masking happens at full resolution, before the downscale,
      so the Brightness row drops the same pixels the OCR pass would. A row
      out of view drops its pixels and its image.

Clicking a row is the base's (`OverviewList.file_clicked`); the "↻" button
keeps its own press.

Copying and pasting a brightness
    The Brightness section selects rows (the base's ctrl/shift-click) and
    gives each a menu: "Copy brightness" puts the threshold the row is masked
    at on the clipboard as plain text, "Paste brightness" writes the number
    on the clipboard to every selected file (to the row alone when it is not
    selected) through `controller.apply_brightness_to` -- MANUAL, applied at
    once like every edit in the review views. Their rows then re-render at
    the new threshold from the strips they already hold. A number typed or
    copied anywhere else pastes too, if the Brightness tab could set it
    (MIN_T..MAX_T).

Views import no `core` module (tests/ui/test_main_window.py): the crop's
source is read as its stored text (`Source` is a str enum), not compared to
`core.project.Source`.
"""
from __future__ import annotations

import random
import re
from collections import OrderedDict

import cv2
import numpy as np
from PyQt6 import sip
from PyQt6.QtCore import QObject, QRectF, QSize, Qt, pyqtSignal
from PyQt6.QtGui import QColor, QFont, QFontMetrics, QImage, QPainter, QPainterPath
from PyQt6.QtWidgets import QApplication, QMenu, QSizePolicy, QWidget

from app.imaging import bgr_to_qimage
from app.masking import DEFAULT_BRIGHTNESS, MAX_T, MIN_T, mask
from app.state_text import brightness_text, crop_text, field_blocking
from app.theme import tokens
from app.views.brightness_view import gallery_plan
from app.views.crop_view import read_samples
from app.views.overview_list import OverviewList, OverviewRow
from app.views.thumbnail import SKIPPED_OPACITY
from app.widgets.base import Button

# --- copy ------------------------------------------------------------------

CROP, BRIGHTNESS = "crop", "brightness"
KINDS = (CROP, BRIGHTNESS)

ANOTHER_TEXT = "↻"
ANOTHER_TIP = "show another sample"
NO_OTHER_TIP = "this file has only one sample"

# What a strip says instead of pixels. Each one says what is true now.
NOTE_LOADING = "loading…"
NOTE_NO_CROP = "no crop yet"
NOTE_NO_SAMPLE = "no sample yet"
NOTE_UNREADABLE = "this sample could not be read"

CAPTION_SEPARATOR = " · "
# entry.<field>.source.value -> the caption's word for who set it
SOURCE_WORDS = {"detected": "detected", "manual": "set by you", "imported": "imported", "hint": "hint"}
# A file with no brightness stored: the row is still masked (at the detector's
# value, else the default), and the caption says at what.
BRIGHTNESS_UNSET = "not set · shown at {threshold}"

# The Brightness row's menu.
COPY_BRIGHTNESS = "Copy brightness ({value})"
PASTE_BRIGHTNESS = "Paste brightness {value}"
PASTE_BRIGHTNESS_TO = "Paste brightness {value} to {n} files"
PASTE_NOTHING = "Paste brightness"            # disabled: no brightness on the clipboard

# --- sizes -----------------------------------------------------------------

STRIP_HEIGHT_BASE = 56            # mockup px: the strip's fixed height
STRIP_HEIGHT = tokens.px(STRIP_HEIGHT_BASE)
STRIP_MIN_WIDTH = tokens.px(120)
STRIP_HINT_WIDTH = tokens.px(480)
NOTE_PAD_X = tokens.px(10)        # the note's text, off the strip's left edge

# --- the book's strip LRU ---------------------------------------------------
#
# Both bounds apply, whichever is reached first. A 4K strip (2688 x 134 BGR)
# is ~1 MB, a 1080p one (1344 x 55) ~0.2 MB: 200 entries is about seven
# screens of rows at 1080p, and the byte bound keeps a 4K folder to ~120 of
# them rather than 200 MB. The arrays are the controller's own (not copies),
# so while its frame cache still holds one this costs nothing extra.

STRIP_CACHE_ENTRIES = 200
STRIP_CACHE_BYTES = 128 * 1024**2


# --------------------------------------------------------------------------
# Reading an entry
# --------------------------------------------------------------------------

def crop_box_of(entry) -> tuple[int, int, int, int] | None:
    """The file's crop box, the one every strip is grabbed with; None
    without a crop."""
    crop = getattr(entry, "crop", None)
    return None if crop is None else (int(crop.x), int(crop.y), int(crop.width), int(crop.height))


def threshold_of(entry) -> int:
    """The threshold a file's Brightness row is masked at -- what the
    Brightness tab previews when it opens the file (`BrightnessTab.
    _sync_preview`): the stored value, else the detector's
    (`evidence["brightness"]["value"]`), else DEFAULT_BRIGHTNESS."""
    if entry.brightness is not None:
        return int(entry.brightness.value)
    auto = ((entry.evidence or {}).get("brightness") or {}).get("value")
    try:
        return int(auto)
    except (TypeError, ValueError):
        return DEFAULT_BRIGHTNESS


def candidate_times(entry, box) -> tuple[float, ...]:
    """The times a file's sample may be shown at, in the order "↻" walks
    them: the Brightness gallery's, else the kept crop samples', else
    `entry.sample_time`. Empty without a crop -- nothing can be grabbed."""
    if box is None:
        return ()
    evidence = entry.evidence or {}
    times = [tile.time for tile in gallery_plan(evidence, box)]
    if not times:
        times = [sample.time for sample in read_samples(evidence.get("crop")) if sample.kept]
    if not times and entry.sample_time is not None:
        times = [entry.sample_time]
    return tuple(dict.fromkeys(float(time) for time in times))


def clipboard_brightness(text: str | None) -> int | None:
    """The threshold `text` names -- a whole number the Brightness tab could
    set (MIN_T..MAX_T), spaces around it allowed -- else None."""
    text = (text or "").strip()
    if not re.fullmatch(r"[0-9]{1,3}", text):
        return None
    value = int(text)
    return value if MIN_T <= value <= MAX_T else None


def _source_word(value) -> str:
    source = getattr(value, "source", None)
    return SOURCE_WORDS.get(str(getattr(source, "value", source) or ""), "")


def _join(*parts: str) -> str:
    return CAPTION_SEPARATOR.join(part for part in parts if part)


def crop_caption(entry) -> tuple[str, str]:
    """(caption, tone) of a Crops row: "576, 1926 · 2688 × 134 · detected",
    in warn tone while the detector's doubt about it blocks review."""
    return (_join(crop_text(entry.crop), _source_word(entry.crop)),
            "warn" if field_blocking(entry, "crop") else "")


def brightness_caption(entry) -> tuple[str, str]:
    """(caption, tone) of a Brightness row: "209 · detected", or the
    threshold the row is shown at when none is stored; warn tone while the
    detector's doubt about it blocks review."""
    if entry.brightness is None:
        text = BRIGHTNESS_UNSET.format(threshold=threshold_of(entry))
    else:
        text = _join(brightness_text(entry.brightness), _source_word(entry.brightness))
    return text, "warn" if field_blocking(entry, "brightness") else ""


# --------------------------------------------------------------------------
# Rendering
# --------------------------------------------------------------------------

def render_strip(strip: np.ndarray, threshold: int | None, width: int, height: int) -> QImage | None:
    """`strip` (BGR) fitted inside width x height, aspect kept, as a QImage
    that owns its pixels. With a `threshold` it is masked first, at full
    resolution, exactly as the OCR pass masks it -- downscaling first would
    blend glyph edges into levels the filter never sees. None for nothing
    to draw."""
    if strip is None or width <= 0 or height <= 0 or strip.size == 0:
        return None
    pixels = strip if strip.ndim == 3 else cv2.cvtColor(strip, cv2.COLOR_GRAY2BGR)
    if threshold is not None:
        pixels = mask(pixels, threshold)
    rows, columns = pixels.shape[:2]
    scale = min(width / columns, height / rows)
    size = (max(1, round(columns * scale)), max(1, round(rows * scale)))
    if size != (columns, rows):
        shrinking = scale < 1.0
        pixels = cv2.resize(pixels, size,
                            interpolation=cv2.INTER_AREA if shrinking else cv2.INTER_LINEAR)
    return bgr_to_qimage(pixels)


def _note_font() -> QFont:
    font = QFont()
    font.setFamilies(tokens.FONT_STACK)
    font.setPointSizeF(tokens.FONT_SIZE_SM * 0.75)      # px -> pt at Qt's 96 dpi logical baseline
    return font


class StripView(QWidget):
    """A row's content: one strip, fitted to a fixed height and drawn
    centred on a dark ground, or a short dim note, centred too, when there
    are no pixels.

    It holds the strip only while its row is in view (`release` drops it)
    and renders it lazily, on paint, for its own size; the rendered image is
    kept for as long as the box, time, threshold and size stay the same."""

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self.setObjectName("OverviewStrip")
        self.setFixedHeight(STRIP_HEIGHT)
        self.setMinimumWidth(STRIP_MIN_WIDTH)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self._strip: np.ndarray | None = None
        self._key: tuple | None = None                  # (box, time) of the strip held
        self._threshold: int | None = None              # None: drawn raw
        self._note = NOTE_LOADING
        self._image: QImage | None = None
        self._image_key: tuple | None = None
        self._dimmed = False
        self.render_count = 0                           # how many times pixels were rendered

    # --- state --------------------------------------------------------------

    def set_strip(self, strip: np.ndarray, key: tuple, threshold: int | None) -> None:
        """Show `strip`, the pixels of `key` = (box, time), masked at
        `threshold` (None: raw)."""
        if strip is self._strip and key == self._key and threshold == self._threshold:
            return
        self._strip, self._key, self._threshold = strip, key, threshold
        self._note = ""
        self.update()

    def set_note(self, text: str) -> None:
        """No pixels: say `text` instead."""
        if self._strip is None and self._note == text:
            return
        self._strip = self._key = self._threshold = None
        self._image = self._image_key = None
        self._note = text
        self.update()

    def release(self) -> None:
        """The row left the view: let go of the strip and its rendered image.
        It shows NOTE_LOADING until it is given pixels again."""
        if self._strip is not None:
            self.set_note(NOTE_LOADING)
        self._image = self._image_key = None

    def set_dimmed(self, dimmed: bool) -> None:
        if bool(dimmed) != self._dimmed:
            self._dimmed = bool(dimmed)
            self.update()

    def has_pixels(self) -> bool:
        return self._strip is not None

    def waiting(self) -> bool:
        """Expecting pixels: neither holding any nor showing a final note."""
        return self._strip is None and self._note == NOTE_LOADING

    def note(self) -> str:
        """What the strip says instead of pixels; "" while it has pixels."""
        return "" if self._strip is not None else self._note

    def key(self) -> tuple | None:
        """(box, time) of the strip held, or None."""
        return self._key

    def threshold(self) -> int | None:
        return self._threshold

    def image(self) -> QImage | None:
        """The strip as drawn at the widget's current size, rendered now if
        the cached one is not for this box, time, threshold and size."""
        if self._strip is None:
            return None
        ratio = self.devicePixelRatioF()
        width, height = round(self.width() * ratio), round(self.height() * ratio)
        key = (self._key, self._threshold, width, height)
        if self._image is None or self._image_key != key:
            image = render_strip(self._strip, self._threshold, width, height)
            if image is not None:
                image.setDevicePixelRatio(ratio)
            self._image, self._image_key = image, key
            self.render_count += 1
        return self._image

    # --- painting -------------------------------------------------------------

    def sizeHint(self) -> QSize:
        return QSize(STRIP_HINT_WIDTH, STRIP_HEIGHT)

    def minimumSizeHint(self) -> QSize:
        return QSize(STRIP_MIN_WIDTH, STRIP_HEIGHT)

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        if self._dimmed:
            painter.setOpacity(SKIPPED_OPACITY)
        bounds = QRectF(self.rect())
        ground = QPainterPath()
        ground.addRoundedRect(bounds, tokens.RADIUS_THUMB, tokens.RADIUS_THUMB)
        painter.fillPath(ground, QColor(tokens.PANEL2))
        image = self.image()
        if image is not None and not image.isNull():
            painter.setClipPath(ground)
            ratio = image.devicePixelRatio() or 1.0
            width, height = image.width() / ratio, image.height() / ratio
            painter.drawImage(QRectF((bounds.width() - width) / 2, (bounds.height() - height) / 2,
                                     width, height), image)
        elif self._note:
            painter.setFont(_note_font())
            painter.setPen(QColor(tokens.DIM2))
            room = bounds.adjusted(NOTE_PAD_X, 0, -NOTE_PAD_X, 0)
            text = QFontMetrics(painter.font()).elidedText(self._note, Qt.TextElideMode.ElideRight,
                                                           max(0, int(room.width())))
            painter.drawText(room, int(Qt.AlignmentFlag.AlignCenter), text)
        painter.end()


# --------------------------------------------------------------------------
# The sample book
# --------------------------------------------------------------------------

class SampleBook(QObject):
    """Which moment each file is shown at, shared by the Crops and the
    Brightness sections, and the strips fetched for them.

    `sync(entry)` (each section calls it whenever it shows a file) reads the
    file's crop box and candidate times; a file seen for the first time, or
    whose current time is no longer a candidate, gets a random candidate
    (`rng.randrange`). `advance(name)` moves to the next one, wrapping.
    `changed(name)` is emitted whenever a file's (box, time) changes, so both
    sections show the same sample."""

    changed = pyqtSignal(str)

    def __init__(self, controller, rng: random.Random | None = None, parent: QObject | None = None, *,
                 max_entries: int = STRIP_CACHE_ENTRIES, max_bytes: int = STRIP_CACHE_BYTES):
        super().__init__(parent)
        self._controller = controller
        self._rng = rng if rng is not None else random.Random()
        self._boxes: dict[str, tuple[int, int, int, int] | None] = {}
        self._candidates: dict[str, tuple[float, ...]] = {}
        self._current: dict[str, float | None] = {}
        self._strips: OrderedDict[tuple, np.ndarray] = OrderedDict()
        self._bytes = 0
        self.max_entries = int(max_entries)
        self.max_bytes = int(max_bytes)
        controller.files_changed.connect(self._on_files_changed)
        controller.project_closed.connect(self.clear)

    # --- samples --------------------------------------------------------------

    def sync(self, entry) -> None:
        """Bring `entry`'s file up to date: its box and candidates, and a new
        random sample only when the one shown is no longer a candidate."""
        name = entry.name
        box = crop_box_of(entry)
        candidates = candidate_times(entry, box)
        known = name in self._candidates
        if known and box == self._boxes[name] and candidates == self._candidates[name]:
            return
        before = (self._boxes.get(name), self._current.get(name))
        current = self._current.get(name)
        if current not in candidates:
            current = candidates[self._rng.randrange(len(candidates))] if candidates else None
        if known and box != self._boxes[name]:
            self._forget_strips(lambda key: key[0] == name and key[1] != box)
        self._boxes[name], self._candidates[name], self._current[name] = box, candidates, current
        if (box, current) != before:
            self.changed.emit(name)

    def box(self, name: str) -> tuple[int, int, int, int] | None:
        return self._boxes.get(name)

    def candidates(self, name: str) -> tuple[float, ...]:
        return self._candidates.get(name, ())

    def current(self, name: str) -> float | None:
        """The time `name` is shown at; None before it was synced, without a
        crop, or without a single candidate."""
        return self._current.get(name)

    def advance(self, name: str) -> float | None:
        """Show `name`'s next candidate (wrapping) and say so. Nothing
        happens with fewer than two."""
        candidates = self._candidates.get(name, ())
        if len(candidates) < 2:
            return self._current.get(name)
        current = self._current.get(name)
        index = candidates.index(current) if current in candidates else -1
        self._current[name] = candidates[(index + 1) % len(candidates)]
        self.changed.emit(name)
        return self._current[name]

    # --- strips ---------------------------------------------------------------

    def strip(self, name: str, box, time: float) -> np.ndarray | None:
        """The strip of `name` at `time` for `box`: from this book's LRU, else
        from the controller's cache (and then kept here too), else None."""
        key = (name, tuple(int(value) for value in box), float(time))
        held = self._strips.get(key)
        if held is not None:
            self._strips.move_to_end(key)
            return held
        fetched = self._controller.strip(name, key[1], key[2])
        if fetched is not None:
            self._keep(key, fetched)
        return fetched

    def unavailable(self, name: str, box, time: float) -> bool:
        """The controller tried this strip and could not read it."""
        return self._controller.strip_unavailable(name, box, time)

    def request(self, name: str, box, time: float) -> None:
        """Ask the controller for one strip; harmless to repeat (it fetches
        each (box, time) at most once at a time). Nothing for a file that is
        no longer in the folder."""
        project = self._controller.project
        if project is None or name not in project.files:
            return
        self._controller.request_strips(name, box, [time])

    def strips_held(self) -> int:
        return len(self._strips)

    def bytes_held(self) -> int:
        return self._bytes

    def clear(self, *_args) -> None:
        if sip.isdeleted(self):
            return
        self._boxes.clear()
        self._candidates.clear()
        self._current.clear()
        self._strips.clear()
        self._bytes = 0

    # --- internals --------------------------------------------------------------

    def _keep(self, key: tuple, strip: np.ndarray) -> None:
        replaced = self._strips.pop(key, None)
        if replaced is not None:
            self._bytes -= int(replaced.nbytes)
        self._strips[key] = strip
        self._bytes += int(strip.nbytes)
        while len(self._strips) > 1 and (len(self._strips) > self.max_entries
                                         or self._bytes > self.max_bytes):
            _oldest, dropped = self._strips.popitem(last=False)
            self._bytes -= int(dropped.nbytes)

    def _forget_strips(self, matches) -> None:
        for key in [key for key in self._strips if matches(key)]:
            self._bytes -= int(self._strips.pop(key).nbytes)

    def _on_files_changed(self) -> None:
        if sip.isdeleted(self):
            return
        project = self._controller.project
        present = set(project.files) if project is not None else set()
        for name in [name for name in self._candidates if name not in present]:
            del self._boxes[name], self._candidates[name], self._current[name]
        self._forget_strips(lambda key: key[0] not in present)


# --------------------------------------------------------------------------
# The sections
# --------------------------------------------------------------------------

class StripList(OverviewList):
    """The Crops (`kind="crop"`) or the Brightness (`kind="brightness"`)
    section: one `OverviewRow` per file, its content a `StripView` and its
    trailing widget the "↻" button. Both sections of a page share one
    `SampleBook` (see `strip_lists`). The Brightness section selects rows and
    copies and pastes brightness values (`context_menu`)."""

    def __init__(self, controller, kind: str, book: SampleBook, parent: QWidget | None = None):
        if kind not in KINDS:
            raise ValueError(f"kind must be one of {KINDS}, not {kind!r}")
        self._kind = kind
        self._book = book
        self._views: dict[str, StripView] = {}
        self._buttons: dict[str, Button] = {}
        self._in_view: dict[str, None] = {}          # the rows last reported shown, in order
        self._updating: str | None = None            # inside update_row for this file
        super().__init__(controller, parent)
        self.set_selectable(kind == BRIGHTNESS)
        book.changed.connect(self._on_sample_changed)
        controller.strips_ready.connect(self._on_strips_ready)

    # --- accessors --------------------------------------------------------------

    @property
    def kind(self) -> str:
        return self._kind

    @property
    def book(self) -> SampleBook:
        return self._book

    def view(self, name: str) -> StripView | None:
        return self._views.get(name)

    def another_button(self, name: str) -> Button | None:
        return self._buttons.get(name)

    def in_view(self) -> list[str]:
        """The rows holding pixels: the ones last reported shown."""
        return list(self._in_view)

    # --- OverviewList hooks ----------------------------------------------------

    def make_row(self, name: str) -> OverviewRow:
        row = super().make_row(name)
        view = StripView()
        row.set_content(view)
        button = Button(ANOTHER_TEXT, variant="ghost", small=True)
        button.setToolTip(ANOTHER_TIP)
        button.setEnabled(False)
        button.clicked.connect(lambda _checked=False, name=name: self._book.advance(name))
        row.set_trailing(button)
        self._views[name], self._buttons[name] = view, button
        return row

    def update_row(self, row: OverviewRow, entry) -> None:
        super().update_row(row, entry)
        name = entry.name
        self._updating = name
        try:
            self._book.sync(entry)
        finally:
            self._updating = None
        caption, tone = crop_caption(entry) if self._kind == CROP else brightness_caption(entry)
        row.set_caption(caption, tone)
        several = len(self._book.candidates(name)) > 1
        button = self._buttons.get(name)
        if button is not None:
            button.setEnabled(several)
            button.setToolTip(ANOTHER_TIP if several else NO_OTHER_TIP)
        view = self._views.get(name)
        if view is not None:
            view.set_dimmed(bool(entry.skipped))
        self._show(name, entry)

    def rows_shown(self, names: list[str]) -> None:
        shown = dict.fromkeys(names)
        for name in self._in_view:
            if name not in shown and name in self._views:
                self._views[name].release()
        self._in_view = shown
        for name in names:
            self._show(name)

    def rebuild(self) -> None:
        super().rebuild()
        for name in [name for name in self._views if self.row(name) is None]:
            del self._views[name], self._buttons[name]
        self._in_view = {name: None for name in self._in_view if name in self._views}

    def set_active(self, active: bool) -> None:
        """Hidden, a section lets go of every strip and image it holds; the
        book's LRU makes coming back instant."""
        super().set_active(active)
        if not self.is_active():
            for name in self._in_view:
                view = self._views.get(name)
                if view is not None:
                    view.release()
            self._in_view = {}

    def context_menu(self, name: str) -> QMenu | None:
        """A Brightness row's menu: copy the threshold the row is masked at,
        and paste the clipboard's onto the selection -- onto this row alone
        when it is not part of the selection. The Crops section has none."""
        project = self._controller.project
        if self._kind != BRIGHTNESS or project is None or name not in project.files:
            return None
        value = threshold_of(self._controller.entry(name))
        pasted = clipboard_brightness(QApplication.clipboard().text())
        selection = self.selection()
        targets = selection if name in selection else [name]
        menu = QMenu(self)
        copy = menu.addAction(COPY_BRIGHTNESS.format(value=value))
        copy.triggered.connect(lambda _checked=False: QApplication.clipboard().setText(str(value)))
        if pasted is None:
            text = PASTE_NOTHING
        elif len(targets) == 1:
            text = PASTE_BRIGHTNESS.format(value=pasted)
        else:
            text = PASTE_BRIGHTNESS_TO.format(value=pasted, n=len(targets))
        paste = menu.addAction(text)
        paste.setEnabled(pasted is not None)
        paste.triggered.connect(lambda _checked=False: self._paste(targets, pasted))
        return menu

    def _paste(self, names: list[str], value: int) -> None:
        """`value` for `names`, less any file that left the folder while the
        menu was open (the folder watcher runs meanwhile)."""
        project = self._controller.project
        present = [] if project is None else [name for name in names if name in project.files]
        if present:
            self._controller.apply_brightness_to(present, value)

    # --- pixels -----------------------------------------------------------------

    def _show(self, name: str, entry=None) -> None:
        """Put `name`'s current sample on its strip. A row in view gets its
        pixels, or asks for them; a row out of view only learns which note
        applies -- it holds no pixels."""
        view = self._views.get(name)
        if view is None:
            return
        box, time = self._book.box(name), self._book.current(name)
        if box is None:
            view.set_note(NOTE_NO_CROP)
            return
        if time is None:
            view.set_note(NOTE_NO_SAMPLE)
            return
        if name not in self._in_view:
            view.set_note(NOTE_LOADING)                 # drops any pixels it held
            return
        strip = self._book.strip(name, box, time)
        if strip is not None:
            if self._kind == BRIGHTNESS:
                if entry is None:
                    entry = self._controller.entry(name)
                view.set_strip(strip, (box, time), threshold_of(entry))
            else:
                view.set_strip(strip, (box, time), None)
        elif self._book.unavailable(name, box, time):
            view.set_note(NOTE_UNREADABLE)
        else:
            view.set_note(NOTE_LOADING)
            self._book.request(name, box, time)

    def _on_sample_changed(self, name: str) -> None:
        """The book moved `name` to another sample (or box): show it, now if
        active, on activation otherwise -- the base's own per-file path. The
        section whose update_row caused it is already showing it."""
        if sip.isdeleted(self) or name == self._updating:
            return
        self._on_file_changed(name)

    def _on_strips_ready(self, name: str) -> None:
        """Strips of `name` arrived, or could not be read. Its row is
        re-checked, and so is every row in view still waiting: the controller
        says nothing when a fetch was cancelled, so a later arrival is when
        such a row asks again."""
        if sip.isdeleted(self) or not self.is_active() or self._controller.project is None:
            return
        files = self._controller.project.files
        for shown in self._in_view:
            view = self._views.get(shown)
            if view is not None and shown in files and (shown == name or view.waiting()):
                self._show(shown)


def strip_lists(controller, *, rng: random.Random | None = None) -> tuple[StripList, StripList]:
    """(crops, brightness): the two sections, sharing one SampleBook.

    The book has no Qt parent: both sections hold it, and it goes when they
    do. `rng` picks each file's first sample (a fresh `random.Random()`
    without one); tests pass a seeded one."""
    book = SampleBook(controller, rng=rng)
    return StripList(controller, CROP, book), StripList(controller, BRIGHTNESS, book)
