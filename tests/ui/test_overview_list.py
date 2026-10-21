"""The rows every Overview section is made of (app/views/overview_list.py)."""
from __future__ import annotations

from pathlib import Path

import pytest
from PyQt6.QtCore import QPoint, QPointF, QRect, Qt
from PyQt6.QtGui import QColor, QContextMenuEvent
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QApplication, QLabel, QPushButton, QWidget

from app.controller import ProjectController
from app.theme import qss, tokens
from app.views.overview_list import OverviewList, OverviewRow

NAMES = [f"ep{index:03d}.mkv" for index in range(1, 41)]


def settle() -> None:
    QApplication.processEvents()
    QApplication.processEvents()


@pytest.fixture
def controller(qapp, fake_runner, tmp_project):
    made = ProjectController(fake_runner, save_debounce_ms=10)
    made.open_folder(str(tmp_project(NAMES)))
    yield made
    made.shutdown(timeout=0.5)


class Recording(OverviewList):
    """A section that records what the base asks of it."""

    def __init__(self, controller):
        self.updates: list[str] = []
        self.shown: list[list[str]] = []
        self.menus: list[tuple[str, list[str]]] = []
        super().__init__(controller)

    def make_row(self, name: str) -> OverviewRow:
        row = super().make_row(name)
        row.set_content(QLabel(name))
        return row

    def update_row(self, row, entry) -> None:
        super().update_row(row, entry)
        self.updates.append(row.name)

    def rows_shown(self, names: list[str]) -> None:
        self.shown.append(names)

    def context_menu(self, name: str):
        self.menus.append((name, self.selection()))
        return None


@pytest.fixture
def section(controller):
    made = Recording(controller)
    made.resize(900, 400)
    made.show()
    settle()
    yield made
    made.close()
    made.deleteLater()


def test_a_section_builds_nothing_until_it_is_first_shown(section):
    assert section.row_names() == []
    assert section.updates == []


def test_activating_builds_one_row_per_file_in_order(section):
    section.set_active(True)
    assert section.row_names() == NAMES
    assert section.updates == NAMES


def test_only_the_rows_in_view_are_reported_shown(section):
    section.set_active(True)
    settle()
    shown = section.shown[-1]
    assert shown and shown == NAMES[:len(shown)]
    assert len(shown) < len(NAMES)
    section.scroll.verticalScrollBar().setValue(section.scroll.verticalScrollBar().maximum())
    settle()
    assert section.shown[-1][-1] == NAMES[-1]
    assert NAMES[0] not in section.shown[-1]


def test_a_hidden_section_only_catches_up_when_shown_again(section, controller):
    section.set_active(True)
    section.set_active(False)
    section.updates.clear()
    controller.file_changed.emit(NAMES[3])
    controller.file_changed.emit(NAMES[1])
    assert section.updates == []
    section.set_active(True)
    assert section.updates == [NAMES[1], NAMES[3]]


def test_an_active_section_updates_the_one_row_that_changed(section, controller):
    section.set_active(True)
    section.updates.clear()
    controller.file_changed.emit(NAMES[5])
    assert section.updates == [NAMES[5]]


def test_skipping_a_file_dims_its_row(section, controller):
    section.set_active(True)
    controller.set_skipped(NAMES[2], True)
    controller.drain_events()
    settle()
    assert section.row(NAMES[2]).property("skipped") is True
    assert section.row(NAMES[0]).property("skipped") is False


def test_clicking_a_row_asks_for_its_file_and_a_button_in_it_does_not(section):
    section.set_active(True)
    settle()
    clicked: list[str] = []
    section.file_clicked.connect(clicked.append)
    row = section.row(NAMES[0])
    QTest.mouseClick(row.content, Qt.MouseButton.LeftButton)
    assert clicked == [NAMES[0]]
    button = QPushButton("↻")
    row.set_trailing(button)
    settle()
    QTest.mouseClick(button, Qt.MouseButton.LeftButton)
    assert clicked == [NAMES[0]]


def test_a_caption_keeps_its_text_and_tone(section):
    section.set_active(True)
    row = section.row(NAMES[0])
    row.set_caption("2688×134 · detected", "warn")
    assert row.caption() == "2688×134 · detected"
    assert row.caption_label.property("tone") == "warn"


# --------------------------------------------------------------------------
# Selecting rows
# --------------------------------------------------------------------------

CTRL = Qt.KeyboardModifier.ControlModifier
SHIFT = Qt.KeyboardModifier.ShiftModifier


def press(section, index: int, modifiers=Qt.KeyboardModifier.NoModifier) -> None:
    QTest.mouseClick(section.row(NAMES[index]).content, Qt.MouseButton.LeftButton, modifiers)


def right_click(section, index: int) -> None:
    row = section.row(NAMES[index])
    QApplication.sendEvent(row, QContextMenuEvent(QContextMenuEvent.Reason.Mouse, QPoint(5, 5),
                                                  row.mapToGlobal(QPoint(5, 5))))


@pytest.fixture
def selectable(section):
    section.set_selectable(True)
    section.set_active(True)
    settle()
    return section


def selected_rows(section) -> list[str]:
    return [name for name in section.row_names() if section.row(name).property("selected") is True]


def test_a_section_selects_nothing_unless_it_is_selectable(section):
    section.set_active(True)
    settle()
    clicked: list[str] = []
    section.file_clicked.connect(clicked.append)
    press(section, 2, CTRL)
    right_click(section, 3)
    assert section.selection() == [] and selected_rows(section) == []
    assert clicked == [NAMES[2]]                     # a ctrl-click still opens the file


def test_ctrl_click_toggles_a_row_without_opening_it(selectable):
    clicked: list[str] = []
    selectable.file_clicked.connect(clicked.append)
    press(selectable, 5, CTRL)
    press(selectable, 2, CTRL)
    assert selectable.selection() == [NAMES[2], NAMES[5]]           # in row order
    assert selected_rows(selectable) == [NAMES[2], NAMES[5]]
    press(selectable, 5, CTRL)
    assert selectable.selection() == [NAMES[2]]
    assert clicked == []


def test_shift_click_selects_the_range_from_the_last_row_clicked(selectable):
    press(selectable, 2, CTRL)
    press(selectable, 6, SHIFT)
    assert selectable.selection() == NAMES[2:7]
    press(selectable, 0, SHIFT)                      # the range still runs from row 2
    assert selectable.selection() == NAMES[0:3]


def test_ctrl_shift_click_adds_a_range_to_the_selection(selectable):
    press(selectable, 1, CTRL)
    press(selectable, 8, CTRL)
    press(selectable, 10, CTRL | SHIFT)
    assert selectable.selection() == [NAMES[1], NAMES[8], NAMES[9], NAMES[10]]


def test_shift_click_with_nothing_clicked_before_selects_that_row(selectable):
    press(selectable, 4, SHIFT)
    assert selectable.selection() == [NAMES[4]]


def test_a_plain_click_still_opens_the_file(selectable):
    clicked: list[str] = []
    selectable.file_clicked.connect(clicked.append)
    press(selectable, 1, CTRL)
    press(selectable, 3)
    assert clicked == [NAMES[3]]


def test_right_clicking_outside_the_selection_selects_that_row_alone(selectable):
    press(selectable, 1, CTRL)
    press(selectable, 2, CTRL)
    right_click(selectable, 7)
    assert selectable.selection() == [NAMES[7]]
    assert selectable.menus == [(NAMES[7], [NAMES[7]])]
    press(selectable, 9, SHIFT)                      # and the range runs from it
    assert selectable.selection() == NAMES[7:10]


def test_right_clicking_inside_the_selection_keeps_it(selectable):
    press(selectable, 1, CTRL)
    press(selectable, 2, CTRL)
    right_click(selectable, 2)
    assert selectable.selection() == [NAMES[1], NAMES[2]]
    assert selectable.menus == [(NAMES[2], [NAMES[1], NAMES[2]])]


class Catcher(QWidget):
    """A parent that records the keys its child leaves unhandled."""

    def __init__(self):
        super().__init__()
        self.keys: list[int] = []

    def keyPressEvent(self, event) -> None:
        self.keys.append(event.key())


def test_esc_clears_the_selection_first_and_only_then_reaches_the_page(controller):
    catcher = Catcher()
    section = Recording(controller)
    section.setParent(catcher)
    catcher.resize(900, 400)
    catcher.show()
    section.resize(900, 400)
    section.set_selectable(True)
    section.set_active(True)
    settle()
    press(section, 1, CTRL)
    QTest.keyClick(section.scroll, Qt.Key.Key_Escape)
    assert section.selection() == [] and selected_rows(section) == []
    assert catcher.keys == []
    QTest.keyClick(section.scroll, Qt.Key.Key_Escape)
    assert catcher.keys == [Qt.Key.Key_Escape]
    catcher.close()
    catcher.deleteLater()


def test_the_selection_lets_go_of_files_that_left_the_folder(selectable, controller):
    press(selectable, 1, CTRL)
    press(selectable, 2, CTRL)
    (Path(controller.project.path) / NAMES[1]).unlink()
    controller._on_folder_settled()
    settle()
    assert selectable.selection() == [NAMES[2]]


def test_selection_changes_are_announced(selectable):
    heard: list[list[str]] = []
    selectable.selection_changed.connect(lambda: heard.append(selectable.selection()))
    press(selectable, 1, CTRL)
    press(selectable, 1, CTRL)
    assert heard == [[NAMES[1]], []]


def test_a_selected_row_is_marked_on_screen(selectable, qapp):
    qss.apply_theme(qapp)
    settle()
    row = selectable.row(NAMES[1])

    def edge_and_ground() -> tuple[str, str]:
        image = selectable.grab(QRect(row.mapTo(selectable, QPoint(0, 0)), row.size())).toImage()
        middle = image.height() // 2
        return QColor(image.pixel(1, middle)).name(), QColor(image.pixel(image.width() - 2, middle)).name()

    assert edge_and_ground() == (tokens.BG, tokens.BG)
    press(selectable, 1, CTRL)
    settle()
    assert edge_and_ground() == (tokens.ACC, tokens.ROW_SELECTED)


def test_ctrl_a_selects_every_row_of_a_section_that_selects(section):
    section.set_active(True)
    settle()
    QTest.keyClick(section.scroll, Qt.Key.Key_A, Qt.KeyboardModifier.ControlModifier)
    assert section.selection() == []
    section.set_selectable(True)
    QTest.keyClick(section.scroll, Qt.Key.Key_A, Qt.KeyboardModifier.ControlModifier)
    assert section.selection() == NAMES
