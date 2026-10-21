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

Views import no `core` module (tests/ui/test_main_window.py): the source is
read as its stored text (`Source` is a str enum), not compared to
`core.project.Source`.
"""
from __future__ import annotations

from app.views.overview_list import OverviewList, OverviewRow
from app.views.ranges_view import WHOLE_FILE_VALUE, Timeline, _span_times

# --- copy ------------------------------------------------------------------

CAPTION_SEPARATOR = " · "
WHOLE_FILE_CAPTION = WHOLE_FILE_VALUE                 # "whole file", as the tab's panel says it
NO_DURATION_CAPTION = "duration not scanned yet"
UNREADABLE_CAPTION = "⚠ can't read stored range {values}"
SOURCE_CAPTION = {                    # entry.time_ranges.source.value -> what the caption adds
    "manual": "set by you",
    "imported": "imported",
}



def ranges_caption(entry, timeline: Timeline) -> tuple[str, str]:
    """(caption, tone) for `entry`'s row, read off its refreshed `timeline`
    so the words match the track. Tone is "warn" for an unreadable stored
    range, else "" (the row's dim caption)."""
    unreadable = timeline.unreadable()
    if unreadable:
        return UNREADABLE_CAPTION.format(values=", ".join(unreadable)), "warn"
    if timeline.duration() <= 0:
        return NO_DURATION_CAPTION, ""
    keeps = timeline.keeps()
    parts = [_span_times(start, end) for start, end in keeps] or [WHOLE_FILE_CAPTION]
    if entry.time_ranges is not None and entry.time_ranges.source.value in SOURCE_CAPTION:
        parts.append(SOURCE_CAPTION[entry.time_ranges.source.value])
    return CAPTION_SEPARATOR.join(parts), ""


class RangesList(OverviewList):
    """The Time ranges section: one `OverviewRow` per file, its content a
    compact, lane-less `Timeline`. Built as the base is:
    `RangesList(controller, parent=None)`."""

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
        return row

    def update_row(self, row: OverviewRow, entry) -> None:
        super().update_row(row, entry)
        timeline = row.content
        timeline.refresh()
        row.set_caption(*ranges_caption(entry, timeline))
