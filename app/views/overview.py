"""The Overview: one page that shows a whole folder at a glance -- every
file's crop, every file's brightness sample, every file's time ranges --
instead of file by file, tab by tab.

The page is a host. Its three sections are `OverviewList`s built elsewhere
(app/views/overview_strips.py, app/views/overview_ranges.py) and imported
inside `overview_lists`, so this module costs nothing to import and a test
can host stand-ins instead (`lists_factory`). The page adds what the
sections share:

- a head bar: the title, a segmented control to switch sections, the
  folder's file count, and "✕ Close" (Esc does the same);
- activation. A section works only while it is on screen (see
  app/views/overview_list.py), so only the current section is ever active,
  and only while the page itself is (`set_active`, from the window). The
  others note what changed and catch up when shown. The page keeps its
  section across close and open: coming back lands where the user was.
- "open this file": a click on a row (a section's `file_clicked`) becomes
  `file_requested(name, tab)`, `tab` being the Stage tab that section is
  about, and the window selects the file and switches to that tab.
- "↶ Undo (N files)", shown while the controller holds a mass edit to put
  back (a Brightness paste, a Time ranges drag or re-detect), and Ctrl+Z
  from anywhere in the page: `controller.undo_mass_edit`.

A folder of ~540 episodes is 540 rows per section; the window builds this
page only when it is first opened (MainWindow.open_overview).

Views import no `core` module (tests/ui/test_main_window.py).
"""
from __future__ import annotations

from collections.abc import Callable

from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtGui import QKeySequence
from PyQt6.QtWidgets import QApplication, QHBoxLayout, QLabel, QStackedWidget, QVBoxLayout, QWidget

from app.theme import tokens
from app.widgets.base import Button, SegmentedControl

# (segment label, the Stage tab title a click in that section opens the file in)
OVERVIEW_SECTIONS = (("Crops", "Crop"), ("Brightness", "Brightness"), ("Time ranges", "Time ranges"))
TITLE = "Overview"
CLOSE_TEXT = "✕ Close"
CLOSE_TOOLTIP = "Back to the review tabs (Esc)"
UNDO_TEXT = "↶ Undo ({files})"
UNDO_TOOLTIP = {                      # controller.mass_undo() field -> what Undo puts back
    "brightness": "Put back the brightness of {files} as it was before the paste (Ctrl+Z)",
    "time_ranges": "Put back the time ranges of {files} as they were before the drag (Ctrl+Z)",
    "redetect": "Put back the time ranges of {files} as they were before re-detecting (Ctrl+Z)",
}
HEAD_MARGIN_X = 14             # mockup px, as the top bar's
HEAD_MARGIN_Y = 8
HEAD_SPACING = 14


def count_text(count: int) -> str:
    return f"{count} {'file' if count == 1 else 'files'}"


def overview_lists(controller) -> list[QWidget]:
    """[crops, brightness, ranges]: the real sections, in OVERVIEW_SECTIONS
    order. Imported here rather than at the top so the window can import
    this module without paying for (or depending on) the sections until the
    page is first opened."""
    from app.views.overview_ranges import RangesList
    from app.views.overview_strips import strip_lists

    crops, brightness = strip_lists(controller)
    return [crops, brightness, RangesList(controller)]


class OverviewPage(QWidget):
    """The head bar over a stack of the sections. `lists_factory(controller)`
    returns one section per OVERVIEW_SECTIONS entry, in that order; each has
    `file_clicked(str)` and `set_active(bool)`."""

    file_requested = pyqtSignal(str, str)     # (file name, Stage tab title to open it in)
    close_requested = pyqtSignal()

    def __init__(self, controller, lists_factory: Callable[[object], list[QWidget]] = overview_lists,
                 parent: QWidget | None = None):
        super().__init__(parent)
        self._controller = controller
        self._active = False
        self._current = 0
        self._sections = list(lists_factory(controller))
        if len(self._sections) != len(OVERVIEW_SECTIONS):
            raise ValueError(f"the overview needs {len(OVERVIEW_SECTIONS)} sections, got {len(self._sections)}")
        self.setObjectName("OverviewPage")
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        # Esc reaches the page from wherever focus is inside it; a click on
        # empty space keeps focus here rather than leaving it outside.
        self.setFocusPolicy(Qt.FocusPolicy.ClickFocus)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        layout.addWidget(self._build_head())

        self.stack = QStackedWidget()
        self.stack.setObjectName("OverviewStack")
        for section, (_label, tab) in zip(self._sections, OVERVIEW_SECTIONS, strict=True):
            section.file_clicked.connect(lambda name, tab=tab: self.file_requested.emit(name, tab))
            self.stack.addWidget(section)
        layout.addWidget(self.stack, 1)

        for signal in (controller.files_changed, controller.project_opened, controller.project_closed):
            signal.connect(self._refresh_count)
        for signal in (controller.mass_undo_changed, controller.project_opened, controller.project_closed):
            signal.connect(self._refresh_undo)
        self._refresh_count()
        self._refresh_undo()

    def _build_head(self) -> QWidget:
        head = QWidget()
        head.setObjectName("OverviewHead")
        head.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        row = QHBoxLayout(head)
        row.setContentsMargins(tokens.px(HEAD_MARGIN_X), tokens.px(HEAD_MARGIN_Y),
                               tokens.px(HEAD_MARGIN_X), tokens.px(HEAD_MARGIN_Y))
        row.setSpacing(tokens.px(HEAD_SPACING))
        self.title_label = QLabel(TITLE)
        self.title_label.setObjectName("OverviewTitle")
        self.segments = SegmentedControl([label for label, _tab in OVERVIEW_SECTIONS])
        for button in self.segments.findChildren(QWidget):
            button.setFocusPolicy(Qt.FocusPolicy.NoFocus)        # as the queue's filter: focus stays put
        self.segments.current_changed.connect(self.set_section)
        self.count_label = QLabel()
        self.count_label.setObjectName("OverviewCount")
        self.close_button = Button(CLOSE_TEXT, "ghost")
        self.close_button.setToolTip(CLOSE_TOOLTIP)
        self.close_button.setFocusPolicy(Qt.FocusPolicy.TabFocus)
        self.close_button.clicked.connect(lambda _checked=False: self.close_requested.emit())
        self.undo_button = Button("", "ghost")
        self.undo_button.setFocusPolicy(Qt.FocusPolicy.TabFocus)
        self.undo_button.clicked.connect(lambda _checked=False: self._controller.undo_mass_edit())
        row.addWidget(self.title_label, 0, Qt.AlignmentFlag.AlignVCenter)
        row.addWidget(self.segments, 0, Qt.AlignmentFlag.AlignVCenter)
        row.addWidget(self.count_label, 0, Qt.AlignmentFlag.AlignVCenter)
        row.addStretch(1)
        row.addWidget(self.undo_button, 0, Qt.AlignmentFlag.AlignVCenter)
        row.addWidget(self.close_button, 0, Qt.AlignmentFlag.AlignVCenter)
        return head

    # --- reading --------------------------------------------------------------

    def sections(self) -> list[QWidget]:
        return list(self._sections)

    def current_section(self) -> int:
        return self._current

    def is_active(self) -> bool:
        return self._active

    # --- state ----------------------------------------------------------------

    def set_active(self, active: bool) -> None:
        """Shown (True) or hidden (False) by the window. Only the current
        section is told; the others are inactive already."""
        active = bool(active)
        if active == self._active:
            return
        self._active = active
        self._sections[self._current].set_active(active)

    def set_section(self, index: int) -> None:
        """Show section `index`. While the page is active the section left
        stops working and the one shown starts (catching up on what changed
        while it was hidden)."""
        if not 0 <= index < len(self._sections) or index == self._current:
            return
        had_focus = self.contains_focus()
        previous, self._current = self._current, index
        self.segments.set_current(index)
        if self._active:
            self._sections[previous].set_active(False)
        self.stack.setCurrentIndex(index)
        if self._active:
            self._sections[index].set_active(True)
        if had_focus:                          # the section hidden held it: keep Esc and the keys here
            self.take_focus()

    def take_focus(self) -> None:
        """Keyboard focus to the current section's list, so the arrow and
        page keys scroll it and Esc closes the page; to the page itself for
        a section without one."""
        scroll = getattr(self._sections[self._current], "scroll", None)
        target = scroll if isinstance(scroll, QWidget) else self
        target.setFocus(Qt.FocusReason.OtherFocusReason)

    def contains_focus(self) -> bool:
        focused = QApplication.focusWidget()
        return focused is not None and (focused is self or self.isAncestorOf(focused))

    # --- events ---------------------------------------------------------------

    def _refresh_count(self, *_args) -> None:
        self.count_label.setText(count_text(len(self._controller.names())))

    def _refresh_undo(self, *_args) -> None:
        held = self._controller.mass_undo()
        if held is not None:
            field, count = held
            self.undo_button.setText(UNDO_TEXT.format(files=count_text(count)))
            self.undo_button.setToolTip(UNDO_TOOLTIP[field].format(files=count_text(count)))
        self.undo_button.setVisible(held is not None)

    def keyPressEvent(self, event) -> None:
        """Esc closes and Ctrl+Z undoes the last mass edit, from the page or
        anything in it that leaves the key unhandled (the lists and buttons
        do; a section with a selection or a drag takes Esc first)."""
        if event.key() == Qt.Key.Key_Escape:
            self.close_requested.emit()
            event.accept()
            return
        if event.matches(QKeySequence.StandardKey.Undo) and self._controller.mass_undo() is not None:
            self._controller.undo_mass_edit()
            event.accept()
            return
        super().keyPressEvent(event)
