"""The Overview's Time ranges section: every file's keep and skip spans, one
row per file, so a folder's ranges are read at a glance instead of file by
file in the Time ranges tab.

Each row is the Time ranges tab's own track (`ranges_view.Timeline`), compact
and read-only as the Crop and Brightness tabs mount it, with two things left
out:

- the speech lane (`lane=False`). Its "speech at ... falls inside the outro"
  check is the tab's business, where the warning can be acted on; worked out
  for 540 rows it would only add a row of blue the eye has to skip over.
- the crop-sample ticks (`set_marks([])`): they say where the Crop tab
  looked, which has nothing to do with what the run keeps.

The keep and skip spans, their stripes, the INTRO / OUTRO labels and the
waveform are the tab's, drawn by the same code -- so a row cannot disagree
with what the tab, and the run, will use.

The caption says what the track draws, in words: the keep spans as the
track's labels write them ("2:33–23:05 · 24:10–27:08"), "whole file" when
nothing is stored, and who set them when it was not detection. A stored range
the track cannot place is named instead, in warn tone, as the tab does
(`ranges_view.UNREADABLE_TEXT`); no duration yet says so.

There are no pixels to fetch: everything is drawn from the entry, so
`rows_shown` is the base's no-op. Clicking a row opens the file (the base's
`file_clicked`).

Editing many files at once
    Rows are selected with the base's ctrl/shift-click, and a selected row
    shows its track's grips. Dragging one moves that edge of that red
    (skipped) section in every selected file: in each, the edge on the same
    side of the matching section (`matching_edge`), the other edge left
    where it is. "Matching" is the section of the same kind when detection
    named both (intro, outro), else the one that overlaps it -- measured
    from the file's start for a section in the first half, from its end for
    one in the second, so episodes of different lengths line up. A file
    without one is left alone. Where each edge goes (`moved_bounds`): to its
    own file's start or end when the drag reached the start or the end,
    otherwise by the same number of seconds; then it is clamped, and closes
    what it reaches, exactly as a drag on its own track would.

    Every selected track draws the gesture live (`Timeline.preview`); the
    release writes every file that changed in one mass edit
    (`controller.set_time_ranges_of`, MANUAL, undoable from the page), Esc
    cancels. A grip taken and let go where it was writes nothing.

    A row's menu re-detects the selection (the row alone when it is not part
    of it): `controller.redetect_time_ranges` hands their ranges back to a
    fresh analysis of the folder, and the page's Undo puts them back.

Views import no `core` module (tests/ui/test_main_window.py): the source is
read as its stored text (`Source` is a str enum), not compared to
`core.project.Source`.
"""
from __future__ import annotations

from dataclasses import dataclass

from PyQt6 import sip
from PyQt6.QtCore import QEvent, Qt
from PyQt6.QtWidgets import QMenu

from app.views.overview_list import OverviewList, OverviewRow
from app.views.ranges_view import (
    SNAP_SECONDS,
    WHOLE_FILE_VALUE,
    Timeline,
    _span_times,
    bound_keeps,
    clamped_bound,
    store_ranges,
)

# --- copy ------------------------------------------------------------------

CAPTION_SEPARATOR = " · "
WHOLE_FILE_CAPTION = WHOLE_FILE_VALUE                 # "whole file", as the tab's panel says it
NO_DURATION_CAPTION = "duration not scanned yet"
DETECTING_CAPTION = "detecting time ranges…"
UNREADABLE_CAPTION = "⚠ can't read stored range {values}"
REDETECT_ONE = "Re-detect time ranges"
REDETECT_MANY = "Re-detect time ranges of {n} files"
SOURCE_CAPTION = {                    # entry.time_ranges.source.value -> what the caption adds
    "manual": "set by you",
    "imported": "imported",
}

# How far apart (seconds) two skipped sections may sit, not overlapping, and
# still be taken for the same one in two files.
MATCH_SLACK = 5.0
# The block kinds that say which section it is. Detection calls any other
# matched block "repeat" -- the same intro can be "intro" in one episode and
# "repeat" in the next -- so that one steers nothing.
MATCHED_KINDS = ("intro", "outro")


def ranges_caption(entry, timeline: Timeline, *, detecting: bool = False) -> tuple[str, str]:
    """(caption, tone) for `entry`'s row, read off its refreshed `timeline`
    so the words match the track. Tone is "warn" for an unreadable stored
    range, else "" (the row's dim caption). `detecting`: an analysis is
    detecting ranges the file does not store yet (controller.
    ranges_detecting), so the "whole file" the track draws is not final."""
    unreadable = timeline.unreadable()
    if unreadable:
        return UNREADABLE_CAPTION.format(values=", ".join(unreadable)), "warn"
    if detecting:
        return DETECTING_CAPTION, ""
    if timeline.duration() <= 0:
        return NO_DURATION_CAPTION, ""
    keeps = timeline.keeps()
    parts = [_span_times(start, end) for start, end in keeps] or [WHOLE_FILE_CAPTION]
    if entry.time_ranges is not None and entry.time_ranges.source.value in SOURCE_CAPTION:
        parts.append(SOURCE_CAPTION[entry.time_ranges.source.value])
    return CAPTION_SEPARATOR.join(parts), ""


# --------------------------------------------------------------------------
# Editing many files at once: which edge, and where it goes
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class Track:
    """What a mass edit reads of one file: the boundaries its track draws
    (keep starts and ends, in order -- (0, duration) for the whole file),
    its duration, and the kind detection gave each skipped section
    ("intro", "outro"), by the section's (start, end)."""

    bounds: tuple[float, ...]
    duration: float
    kinds: dict


def track_of(timeline: Timeline | None) -> Track | None:
    """`timeline`'s file as a Track; None when a mass edit must leave it
    alone -- no duration yet, or a stored range the track cannot place."""
    if timeline is None or timeline.duration() <= 0 or timeline.unreadable():
        return None
    keeps = timeline.drawn_keeps()
    kinds = {(span.start, span.end): span.kind for span in timeline.spans() if not span.keep}
    return Track(tuple(float(value) for span in keeps for value in span), timeline.duration(), kinds)


def _section(track: Track, index: int) -> tuple[float, float]:
    """The skipped section boundary `index` is an edge of: an odd boundary
    ends a keep, so it starts the section after it; an even one starts a
    keep, so it ends the section before it. At the file's start or end that
    section may be empty: a keep runs from 0:00, or to the end."""
    bounds = track.bounds
    if index % 2:
        return bounds[index], (bounds[index + 1] if index + 1 < len(bounds) else track.duration)
    return (bounds[index - 1] if index > 0 else 0.0), bounds[index]


def _empty(section: tuple[float, float]) -> bool:
    return section[1] - section[0] < SNAP_SECONDS


def _anchored(track: Track, section: tuple[float, float], from_end: bool) -> tuple[float, float]:
    start, end = section
    return (track.duration - end, track.duration - start) if from_end else (start, end)


def matching_edge(reference: Track, index: int, target: Track) -> int | None:
    """The boundary of `target` that is the same edge as `reference`'s
    boundary `index`: the same side (start or end) of the matching skipped
    section. None when `target` has none -- it is left alone.

    The matching section is, among the target's on that side: of the same
    kind when the reference's is one detection named intro or outro
    (MATCHED_KINDS) and the target has such a section; then the one
    overlapping it most -- measured from the file's start for a section in
    the first half of the reference, from its end for one in the second
    half -- or, overlapping none, the nearest within MATCH_SLACK seconds. An empty section (a keep running from 0:00,
    or to the end) matches only an empty one at the same end of the file."""
    section = _section(reference, index)
    candidates = [(edge, _section(target, edge)) for edge in range(index % 2, len(target.bounds), 2)]
    if _empty(section):
        at_start = section[0] < reference.duration / 2
        return next((edge for edge, other in candidates
                     if _empty(other) and (other[0] < target.duration / 2) == at_start), None)
    from_end = (section[0] + section[1]) / 2 > reference.duration / 2
    start, end = _anchored(reference, section, from_end)
    candidates = [(edge, other) for edge, other in candidates if not _empty(other)]
    kind = reference.kinds.get(section, "")
    if kind in MATCHED_KINDS and any(target.kinds.get(other, "") == kind for _edge, other in candidates):
        candidates = [(edge, other) for edge, other in candidates if target.kinds.get(other, "") == kind]
    best, best_overlap = None, -MATCH_SLACK
    for edge, other in candidates:
        other_start, other_end = _anchored(target, other, from_end)
        overlap = min(end, other_end) - max(start, other_start)      # negative: the gap between them
        if overlap >= best_overlap:
            best, best_overlap = edge, overlap
    return best


def moved_bounds(reference: Track, index: int, value: float, target: Track, edge: int) -> list[float]:
    """`target`'s boundaries with `edge` moved as `reference`'s boundary
    `index` was, to `value` (where the reference's own clamp put it): to
    the target's own start or end when it reached the reference's, else by
    the same number of seconds. Then clamped as a drag on the target's own
    track would be (`clamped_bound`), so it stops at a neighbour and closes
    what it reaches."""
    if value <= 0:
        wanted = 0.0
    elif value > reference.duration - SNAP_SECONDS:
        wanted = target.duration
    else:
        wanted = target.bounds[edge] + (value - reference.bounds[index])
    bounds = list(target.bounds)
    bounds[edge] = clamped_bound(bounds, target.duration, edge, wanted)
    return bounds


@dataclass
class _Gesture:
    """A mass drag under way: the row whose grip was taken, its file as it
    was, the boundary, where that boundary is now, and the other selected
    files that have the same edge -- each its Track and that edge."""

    name: str
    reference: Track
    index: int
    value: float
    targets: dict


class RangesList(OverviewList):
    """The Time ranges section: one `OverviewRow` per file, its content a
    compact, lane-less `Timeline`. Built as the base is:
    `RangesList(controller, parent=None)`. Rows are selectable, and a
    selected row's grips drag that edge in every selected file (see the
    module's docstring)."""

    def __init__(self, controller, parent=None):
        self._gesture: _Gesture | None = None
        super().__init__(controller, parent)
        self.set_selectable(True)
        self.selection_changed.connect(self._show_grips)

    def timeline(self, name: str) -> Timeline | None:
        """`name`'s track, or None when it has no row."""
        row = self.row(name)
        return row.content if row is not None else None

    # --- OverviewList hooks -------------------------------------------------

    def make_row(self, name: str) -> OverviewRow:
        row = super().make_row(name)
        timeline = Timeline(self._controller, mode="compact", lane=False)
        timeline.set_marks([])
        timeline.set_file(name)
        row.set_content(timeline)
        row.setMouseTracking(True)                     # the cursor over a selected row's grips
        row.installEventFilter(self)
        return row

    def update_row(self, row: OverviewRow, entry) -> None:
        super().update_row(row, entry)
        timeline = row.content
        timeline.refresh()
        row.set_caption(*ranges_caption(entry, timeline, detecting=self._controller.ranges_detecting(entry.name)))

    def rebuild(self) -> None:
        self._cancel()
        super().rebuild()

    def set_active(self, active: bool) -> None:
        if not active:
            self._cancel()
        super().set_active(active)

    def context_menu(self, name: str) -> QMenu | None:
        """A row's menu: re-detect the time ranges of the selection -- of
        this row alone when it is not part of it. Disabled in a folder of
        one file, which has no other episode to match against."""
        project = self._controller.project
        if project is None or name not in project.files:
            return None
        selection = self.selection()
        targets = selection if name in selection else [name]
        menu = QMenu(self)
        action = menu.addAction(REDETECT_ONE if len(targets) == 1 else REDETECT_MANY.format(n=len(targets)))
        action.setEnabled(self._controller.can_redetect_ranges())
        action.triggered.connect(lambda _checked=False: self._redetect(targets))
        return menu

    def _redetect(self, names: list[str]) -> None:
        """`names`, less any file that left the folder while the menu was open."""
        project = self._controller.project
        present = [] if project is None else [name for name in names if name in project.files]
        if present:
            self._controller.redetect_time_ranges(present)

    # --- the mass drag --------------------------------------------------------

    def _show_grips(self) -> None:
        for name in self.row_names():
            self.timeline(name).set_grips_shown(self.row(name).is_selected())

    def eventFilter(self, watched, event) -> bool:
        """A selected row's presses, moves and releases, before the row's own
        handling: a press on a grip starts a gesture (and opens no file)."""
        if sip.isdeleted(self) or not isinstance(watched, OverviewRow):
            return False
        kind = event.type()
        if kind == QEvent.Type.MouseButtonPress:
            return self._press(watched, event)
        if kind == QEvent.Type.MouseMove:
            return self._move(watched, event)
        if kind == QEvent.Type.MouseButtonRelease:
            return self._release(event)
        return False

    def _grip_under(self, row: OverviewRow, event) -> int | None:
        timeline = row.content
        return timeline.grip_at(timeline.mapFromGlobal(event.globalPosition()).x())

    def _press(self, row: OverviewRow, event) -> bool:
        plain = not event.modifiers() & (Qt.KeyboardModifier.ControlModifier | Qt.KeyboardModifier.ShiftModifier)
        if event.button() != Qt.MouseButton.LeftButton or not plain or not row.is_selected():
            return False
        index = self._grip_under(row, event)
        reference = track_of(row.content) if index is not None else None
        if reference is None:
            return False
        targets = {}
        for name in self.selection():
            track = track_of(self.timeline(name)) if name != row.name else None
            edge = None if track is None else matching_edge(reference, index, track)
            if edge is not None:
                targets[name] = (track, edge)
        self._gesture = _Gesture(row.name, reference, index, reference.bounds[index], targets)
        self.scroll.setFocus(Qt.FocusReason.MouseFocusReason)     # so Esc reaches keyPressEvent
        return True

    def _move(self, row: OverviewRow, event) -> bool:
        gesture = self._gesture
        if gesture is None:
            over = row.is_selected() and self._grip_under(row, event) is not None
            row.setCursor(Qt.CursorShape.SizeHorCursor if over else Qt.CursorShape.PointingHandCursor)
            return False
        timeline = self.timeline(gesture.name)
        reference = gesture.reference
        time = timeline.time_at(timeline.mapFromGlobal(event.globalPosition()).x())
        value = clamped_bound(list(reference.bounds), reference.duration, gesture.index, time)
        if value != gesture.value:
            gesture.value = value
            for name, _track, bounds in self._moves(gesture):
                self.timeline(name).preview(bounds)
        return True

    def _release(self, event) -> bool:
        gesture = self._gesture
        if gesture is None or event.button() != Qt.MouseButton.LeftButton:
            return False
        self._gesture = None
        project = self._controller.project
        changes = {}
        if gesture.value != gesture.reference.bounds[gesture.index] and project is not None:
            for name, track, bounds in self._moves(gesture):
                keeps = bound_keeps(bounds)
                if name in project.files and keeps != bound_keeps(track.bounds):
                    changes[name] = store_ranges(keeps, track.duration)
        if changes:
            self._controller.set_time_ranges_of(changes)
        self._end_preview(gesture)
        return True

    def _moves(self, gesture: _Gesture) -> list[tuple[str, Track, list[float]]]:
        """(file, its Track, its boundaries now) for the dragged file and
        every file that follows it, in row order."""
        reference = gesture.reference
        dragged = list(reference.bounds)
        dragged[gesture.index] = gesture.value
        moves = {gesture.name: (reference, dragged)}
        for name, (track, edge) in gesture.targets.items():
            moves[name] = (track, moved_bounds(reference, gesture.index, gesture.value, track, edge))
        return [(name, *moves[name]) for name in self.row_names() if name in moves]

    def _end_preview(self, gesture: _Gesture) -> None:
        for name in (gesture.name, *gesture.targets):
            timeline = self.timeline(name)
            if timeline is not None:
                timeline.preview(None)

    def _cancel(self) -> bool:
        """Drop a gesture under way, writing nothing; False when there was none."""
        gesture, self._gesture = getattr(self, "_gesture", None), None
        if gesture is None:
            return False
        self._end_preview(gesture)
        return True

    def keyPressEvent(self, event) -> None:
        """Esc cancels a drag under way; otherwise it is the base's."""
        if event.key() == Qt.Key.Key_Escape and self._cancel():
            event.accept()
            return
        super().keyPressEvent(event)
