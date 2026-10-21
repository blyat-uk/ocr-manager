"""The rows every Overview section is made of (app/views/overview_list.py)."""
from __future__ import annotations

import pytest
from PyQt6.QtCore import QPointF, Qt
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QApplication, QLabel, QPushButton

from app.controller import ProjectController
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

