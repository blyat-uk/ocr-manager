"""What every section of the Overview page is made of (app/views/overview.py):
one scrolling column of `OverviewRow`s, one per file of the folder, in the
queue's order.

The Overview shows a whole folder at a glance -- every crop, every
brightness sample, every set of time ranges -- so a folder of 540 files is
540 rows. That is affordable as widgets (the queue does the same), on two
conditions this base enforces for its sections:

- A section works only while it is on screen (`set_active`). A hidden one
  only notes what changed and catches up when it is shown again, so the
  Overview costs nothing while the user is in the review tabs.
- A section loads its pixels for the rows in view, not for the folder:
  `rows_shown` is called, coalesced, with the rows inside the viewport (plus
  half a viewport either side) whenever that set may have changed --
  activation, scrolling, resizing, a rebuild. A section that fetches nothing
  ignores it.

A row is clickable as a whole: a left press anywhere but on a button in it
asks for the file (`file_clicked`), which the page turns into "open this file
in the matching review tab". Content widgets are made transparent to the
mouse so they cannot swallow that press.

A section may let the user select rows (`set_selectable`), to act on many
files at once: ctrl-click toggles a row, shift-click selects the run of rows
from the last one clicked (ctrl-shift-click adds it), and a right-click on a
row outside the selection selects that row alone -- the file manager's rules
-- before the section's `context_menu` for it is shown. Ctrl+A selects every
row. A plain click still opens the file, and Esc clears the selection
before it reaches the page.

Views import no `core` module (tests/ui/test_main_window.py): everything here
reads the model through the controller.
"""
from __future__ import annotations

from PyQt6 import sip
from PyQt6.QtCore import QEvent, QPoint, Qt, pyqtSignal
from PyQt6.QtGui import QKeySequence
from PyQt6.QtWidgets import QApplication, QHBoxLayout, QMenu, QScrollArea, QVBoxLayout, QWidget

from app.theme import tokens
from app.views.deferred import Deferred
from app.widgets.base import ElidedLabel, repolish

NAME_WIDTH = 220              # mockup px: the file name / caption column
ROW_MARGIN_X = 10
ROW_MARGIN_Y = 6
ROW_SPACING = 12
META_SPACING = 2
PREFETCH = 0.5                # viewports above and below that count as "in view"


class OverviewRow(QWidget):
    """One file: its name and a one-line caption on the left, the section's
    content in the middle, and an optional trailing widget (a button) on the
    right. Styled by the stylesheet (`#OverviewRow`, `#OverviewName`,
    `#OverviewCaption`), dimmed when the file is skipped, marked when
    selected.

    A left press says `clicked`, or `modified_click` (name, ctrl, shift) with
    Ctrl or Shift held; a right-click says `context_requested`."""

    clicked = pyqtSignal(str)
    modified_click = pyqtSignal(str, bool, bool)
    context_requested = pyqtSignal(str, QPoint)

    def __init__(self, name: str, parent: QWidget | None = None):
        super().__init__(parent)
        self.name = name
        self.setObjectName("OverviewRow")
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        self.setAttribute(Qt.WidgetAttribute.WA_Hover, True)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setProperty("skipped", False)
        self.setProperty("selected", False)
        self._layout = QHBoxLayout(self)
        self._layout.setContentsMargins(tokens.px(ROW_MARGIN_X), tokens.px(ROW_MARGIN_Y),
                                        tokens.px(ROW_MARGIN_X), tokens.px(ROW_MARGIN_Y))
        self._layout.setSpacing(tokens.px(ROW_SPACING))
        meta = QWidget()
        meta.setFixedWidth(tokens.px(NAME_WIDTH))
        meta_layout = QVBoxLayout(meta)
        meta_layout.setContentsMargins(0, 0, 0, 0)
        meta_layout.setSpacing(tokens.px(META_SPACING))
        self.name_label = ElidedLabel(name)
        self.name_label.setObjectName("OverviewName")
        self.caption_label = ElidedLabel("", tip_when_elided=True)
        self.caption_label.setObjectName("OverviewCaption")
        self.caption_label.setProperty("tone", "")
        meta_layout.addWidget(self.name_label)
        meta_layout.addWidget(self.caption_label)
        meta_layout.addStretch(1)
        self._layout.addWidget(meta, 0, Qt.AlignmentFlag.AlignVCenter)
        self.content: QWidget | None = None
        self.trailing: QWidget | None = None

    def set_content(self, widget: QWidget) -> None:
        """Put `widget` in the middle, taking the width the row has left.
        It is made transparent to the mouse: the row is what is clicked."""
        widget.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        index = 1 if self.content is None else self._layout.indexOf(self.content)
        if self.content is not None:
            self._layout.removeWidget(self.content)
            self.content.setParent(None)
        self._layout.insertWidget(index, widget, 1)
        self.content = widget

    def set_trailing(self, widget: QWidget) -> None:
        """Put `widget` (a small button) at the right end. A button keeps
        its own press, so clicking it does not open the file."""
        if self.trailing is not None:
            self._layout.removeWidget(self.trailing)
            self.trailing.setParent(None)
        self._layout.addWidget(widget, 0, Qt.AlignmentFlag.AlignVCenter)
        self.trailing = widget

    def caption(self) -> str:
        return self.caption_label.full_text()

    def set_caption(self, text: str, tone: str = "") -> None:
        """`tone`: "" (dim), "warn" or "bad"."""
        if self.caption_label.full_text() != text:
            self.caption_label.set_full_text(text)
        if self.caption_label.property("tone") != tone:
            self.caption_label.setProperty("tone", tone)
            repolish(self.caption_label)

    def set_skipped(self, skipped: bool) -> None:
        if self.property("skipped") != skipped:
            self.setProperty("skipped", skipped)
            repolish(self)
            repolish(self.name_label)
            repolish(self.caption_label)

    def set_selected(self, selected: bool) -> None:
        if self.property("selected") != selected:
            self.setProperty("selected", selected)
            repolish(self)

    def is_selected(self) -> bool:
        return self.property("selected") is True

    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            ctrl = bool(event.modifiers() & Qt.KeyboardModifier.ControlModifier)
            shift = bool(event.modifiers() & Qt.KeyboardModifier.ShiftModifier)
            if ctrl or shift:
                self.modified_click.emit(self.name, ctrl, shift)
            else:
                self.clicked.emit(self.name)
        super().mousePressEvent(event)

    def contextMenuEvent(self, event) -> None:
        self.context_requested.emit(self.name, event.globalPos())


class OverviewList(QWidget):
    """A scrolling column of `OverviewRow`s, one per file in
    `controller.names()` order. Sections subclass it and override the three
    hooks: `make_row` (build a row and its content), `update_row` (show the
    entry's current values) and `rows_shown` (fetch pixels for the rows in
    view).

    It follows the controller itself: `files_changed` rebuilds the rows,
    `file_changed` updates one, `folder_changed` updates every row -- but only
    while active; while hidden it remembers what went stale and catches up
    in `set_active(True)`.

    Selecting rows is off until `set_selectable(True)`; the selection only
    ever holds files that have a row, and `selection_changed` says when it
    changed."""

    file_clicked = pyqtSignal(str)
    selection_changed = pyqtSignal()

    def __init__(self, controller, parent: QWidget | None = None):
        super().__init__(parent)
        self._controller = controller
        self._rows: dict[str, OverviewRow] = {}
        self._active = False
        self._stale = True                     # the rows no longer match the file list
        self._dirty: set[str] = set()          # rows whose file changed while hidden
        self._selectable = False
        self._selection: set[str] = set()
        self._anchor: str | None = None        # where a shift-click's run of rows starts
        self._shown_later = Deferred(self._report_shown, self)
        self.setObjectName("OverviewList")
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        self.scroll = QScrollArea()
        self.scroll.setObjectName("OverviewScroll")
        self.scroll.setWidgetResizable(True)
        self.scroll.setFrameShape(QScrollArea.Shape.NoFrame)
        self.scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.body = QWidget()
        self.body.setObjectName("OverviewBody")
        self._column = QVBoxLayout(self.body)
        self._column.setContentsMargins(0, 0, 0, 0)
        self._column.setSpacing(0)
        self._column.addStretch(1)
        self.scroll.setWidget(self.body)
        layout.addWidget(self.scroll)
        self.scroll.verticalScrollBar().valueChanged.connect(self._shown_later.schedule)
        self.scroll.verticalScrollBar().rangeChanged.connect(self._shown_later.schedule)
        controller.files_changed.connect(self._on_files_changed)
        controller.file_changed.connect(self._on_file_changed)
        controller.folder_changed.connect(self._on_folder_changed)
        controller.project_closed.connect(self._on_files_changed)

    # --- hooks for sections -------------------------------------------------

    def make_row(self, name: str) -> OverviewRow:
        """A new row for `name`. Sections build their content here."""
        return OverviewRow(name)

    def update_row(self, row: OverviewRow, entry) -> None:
        """Show `entry`'s current values on `row`. Sections call super()."""
        row.set_skipped(bool(entry.skipped))

    def rows_shown(self, names: list[str]) -> None:
        """The rows now in view (and half a viewport either side), in
        order, while active. Sections that fetch pixels do it here; asking
        again for something already asked for must be harmless."""

    def context_menu(self, name: str) -> QMenu | None:
        """The menu a right-click on `name`'s row shows, built fresh so its
        texts are current (the selection is already settled), or None for no
        menu. The base shows it and deletes it after."""
        return None

    # --- state --------------------------------------------------------------

    def is_active(self) -> bool:
        return self._active

    def set_active(self, active: bool) -> None:
        """Shown (True) or hidden (False). Becoming active catches up on
        everything that changed while hidden."""
        self._active = bool(active)
        if not self._active:
            return
        if self._stale:
            self.rebuild()
        else:
            for name in [name for name in self._rows if name in self._dirty]:
                self._update(name)
            self._dirty.clear()
        self._shown_later.schedule()

    def set_selectable(self, selectable: bool) -> None:
        """Let the user select rows (off by default). Turning it off clears
        the selection."""
        self._selectable = bool(selectable)
        if not self._selectable:
            self.clear_selection()
            self._anchor = None

    def is_selectable(self) -> bool:
        return self._selectable

    def selection(self) -> list[str]:
        """The selected files, in row order."""
        return [name for name in self._rows if name in self._selection]

    def set_selection(self, names) -> None:
        """Select exactly `names` (those that have a row)."""
        wanted = {name for name in names if name in self._rows}
        if wanted == self._selection:
            return
        for name in wanted ^ self._selection:
            self._rows[name].set_selected(name in wanted)
        self._selection = wanted
        self.selection_changed.emit()

    def clear_selection(self) -> bool:
        """Select nothing; False when nothing was selected."""
        if not self._selection:
            return False
        self.set_selection(())
        return True

    def row_names(self) -> list[str]:
        """The files the rows show, in order."""
        return list(self._rows)

    def row(self, name: str) -> OverviewRow | None:
        return self._rows.get(name)

    def rebuild(self) -> None:
        """One row per file, in order: rows of files still there are kept,
        rows of files gone are removed (unparented, so they are not drawn
        again), new files get a row. Every row is then updated."""
        project = self._controller.project
        names = self._controller.names() if project is not None else []
        for name in [name for name in self._rows if name not in names]:
            row = self._rows.pop(name)
            self._column.removeWidget(row)
            row.setParent(None)
            row.deleteLater()
        for index, name in enumerate(names):
            row = self._rows.get(name)
            if row is None:
                row = self.make_row(name)
                row.clicked.connect(self.file_clicked)
                row.modified_click.connect(self._on_modified_click)
                row.context_requested.connect(self._on_row_context)
                self._rows[name] = row
            self._column.insertWidget(index, row)
        self._rows = {name: self._rows[name] for name in names}
        if self._anchor not in self._rows:
            self._anchor = None
        if not self._selection <= set(self._rows):
            self._selection &= set(self._rows)
            self.selection_changed.emit()
        for name in names:
            self._update(name)
        self._stale = False
        self._dirty.clear()
        self._shown_later.schedule()

    def visible_names(self) -> list[str]:
        """The rows inside the viewport, widened by PREFETCH viewports above
        and below, in order. Nothing while hidden."""
        if not self._active or not self.isVisible():
            return []
        # Rows just added are laid out a turn later: the column, then the
        # scroll area growing the body to fit it. Until both happened every
        # row is squeezed into the viewport and would all count as in view.
        for _ in range(2):
            QApplication.sendPostedEvents(None, QEvent.Type.LayoutRequest)
        viewport = self.scroll.viewport().height()
        top = self.scroll.verticalScrollBar().value() - PREFETCH * viewport
        bottom = self.scroll.verticalScrollBar().value() + (1 + PREFETCH) * viewport
        return [name for name, row in self._rows.items()
                if row.y() < bottom and row.y() + row.height() > top]

    # --- selecting ------------------------------------------------------------

    def _on_modified_click(self, name: str, ctrl: bool, shift: bool) -> None:
        """Ctrl toggles the row; Shift selects the run from the last row
        clicked (or from this one, with none), Ctrl-Shift adds that run. In a
        section that selects nothing, it is a plain click."""
        if not self._selectable:
            self.file_clicked.emit(name)
            return
        self.scroll.setFocus(Qt.FocusReason.MouseFocusReason)      # so Esc reaches keyPressEvent
        if not shift:
            self._anchor = name
            self.set_selection(self._selection ^ {name})
            return
        if self._anchor not in self._rows:
            self._anchor = name
        names = list(self._rows)
        first, last = sorted((names.index(self._anchor), names.index(name)))
        run = set(names[first:last + 1])
        self.set_selection(self._selection | run if ctrl else run)

    def _on_row_context(self, name: str, position: QPoint) -> None:
        if self._selectable:
            self.scroll.setFocus(Qt.FocusReason.MouseFocusReason)
            if name not in self._selection:
                self._anchor = name
                self.set_selection({name})
        menu = self.context_menu(name)
        if menu is None:
            return
        menu.exec(position)
        menu.deleteLater()

    def keyPressEvent(self, event) -> None:
        """Esc clears the selection (with none, it goes on to the page);
        Ctrl+A selects every row."""
        if event.key() == Qt.Key.Key_Escape and self.clear_selection():
            event.accept()
            return
        if self._selectable and event.matches(QKeySequence.StandardKey.SelectAll):
            self.set_selection(self._rows)
            event.accept()
            return
        super().keyPressEvent(event)

    # --- following the controller ------------------------------------------

    def _update(self, name: str) -> None:
        row = self._rows.get(name)
        if row is None or self._controller.project is None or name not in self._controller.project.files:
            return
        self.update_row(row, self._controller.entry(name))

    def _on_files_changed(self, *_args) -> None:
        if sip.isdeleted(self):
            return
        self._stale = True
        if self._active:
            self.rebuild()

    def _on_file_changed(self, name: str) -> None:
        if sip.isdeleted(self) or name not in self._rows:
            return
        if self._active:
            self._update(name)
            self._shown_later.schedule()
        else:
            self._dirty.add(name)

    def _on_folder_changed(self) -> None:
        if sip.isdeleted(self):
            return
        if self._active:
            for name in self._rows:
                self._update(name)
            self._shown_later.schedule()
        else:
            self._dirty.update(self._rows)

    def _report_shown(self) -> None:
        names = self.visible_names()
        if names:
            self.rows_shown(names)

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self._shown_later.schedule()

    def showEvent(self, event) -> None:
        super().showEvent(event)
        self._shown_later.schedule()
