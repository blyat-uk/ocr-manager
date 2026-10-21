"""The Overview page (app/views/overview.py): the host of the three
sections -- which one shows, which one works, and what a click in one asks
the window for. Stand-in sections record what the page tells them; the real
ones are opened through the window in tests/ui/test_main_window.py.
"""
from __future__ import annotations

import pytest
from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QApplication, QPushButton, QWidget

from app.controller import ProjectController
from app.views.overview import OVERVIEW_SECTIONS, UNDO_TOOLTIP, OverviewPage, count_text

NAMES = ["a.mkv", "b.mkv", "c.mkv"]


def settle() -> None:
    QApplication.processEvents()


class StubSection(QWidget):
    """What the page needs of a section: `file_clicked` and `set_active`
    (recorded), plus `row_names` like the real ones."""

    file_clicked = pyqtSignal(str)

    def __init__(self, controller):
        super().__init__()
        self._controller = controller
        self.calls: list[bool] = []

    def set_active(self, active: bool) -> None:
        self.calls.append(bool(active))

    def is_active(self) -> bool:
        return bool(self.calls) and self.calls[-1]

    def row_names(self) -> list[str]:
        return self._controller.names() if self.is_active() else []


def stub_lists(controller) -> list[QWidget]:
    return [StubSection(controller) for _ in OVERVIEW_SECTIONS]


@pytest.fixture
def controller(qapp, fake_runner, tmp_project):
    made = ProjectController(fake_runner, save_debounce_ms=10)
    made.open_folder(str(tmp_project(NAMES)))
    yield made
    made.shutdown(timeout=0.5)


@pytest.fixture
def page(controller):
    made = OverviewPage(controller, stub_lists)
    made.resize(900, 500)
    made.show()
    settle()
    yield made
    made.close()
    made.deleteLater()


def active(page: OverviewPage) -> list[bool]:
    return [section.is_active() for section in page.sections()]


def test_the_head_names_the_page_its_sections_and_the_files(page):
    assert page.title_label.text() == "Overview"
    assert page.segments.labels() == ["Crops", "Brightness", "Time ranges"]
    assert page.count_label.text() == "3 files"
    assert page.close_button.text() == "✕ Close"
    assert page.current_section() == 0
    assert page.stack.currentWidget() is page.sections()[0]


def test_nothing_works_until_the_page_is_shown_and_then_only_the_current_section(page):
    assert [section.calls for section in page.sections()] == [[], [], []]
    page.set_active(True)
    assert active(page) == [True, False, False]
    assert page.sections()[0].row_names() == NAMES
    assert page.sections()[1].row_names() == []


def test_switching_sections_moves_the_activation(page):
    page.set_active(True)
    page.set_section(2)
    assert active(page) == [False, False, True]
    assert page.stack.currentWidget() is page.sections()[2]
    assert page.segments.current() == 2
    page.segments.findChildren(QPushButton)[1].click()          # the segmented control does the same
    assert page.current_section() == 1
    assert active(page) == [False, True, False]
    assert page.sections()[0].calls == [True, False]           # told once each way, never twice


def test_hiding_the_page_stops_every_section_and_it_keeps_its_place(page):
    page.set_active(True)
    page.set_section(1)
    page.set_active(False)
    assert active(page) == [False, False, False]

    page.set_section(2)                                         # switched while hidden: nothing starts
    assert active(page) == [False, False, False]
    assert page.sections()[2].calls == []

    page.set_active(True)                                       # opened again: where the user left it
    assert page.current_section() == 2
    assert active(page) == [False, False, True]


def test_a_click_in_a_section_asks_for_that_file_in_its_tab(page):
    requested: list[tuple[str, str]] = []
    page.file_requested.connect(lambda name, tab: requested.append((name, tab)))
    for section, name in zip(page.sections(), NAMES, strict=True):
        section.file_clicked.emit(name)
    assert requested == [("a.mkv", "Crop"), ("b.mkv", "Brightness"), ("c.mkv", "Time ranges")]
    assert [tab for _label, tab in OVERVIEW_SECTIONS] == ["Crop", "Brightness", "Time ranges"]


def test_close_and_esc_ask_to_close(page):
    closes: list[bool] = []
    page.close_requested.connect(lambda: closes.append(True))
    page.close_button.click()
    assert len(closes) == 1
    QTest.keyClick(page, Qt.Key.Key_Escape)
    assert len(closes) == 2
    QTest.keyClick(page.sections()[1], Qt.Key.Key_Escape)       # from inside a section, too
    assert len(closes) == 3
    QTest.keyClick(page, Qt.Key.Key_A)                          # other keys are not a close
    assert len(closes) == 3


def test_the_file_count_follows_the_folder(page, controller, tmp_project):
    controller.open_folder(str(tmp_project(["x.mkv"])))
    settle()
    assert page.count_label.text() == "1 file"
    controller.open_folder(str(tmp_project([f"ep{index:02d}.mkv" for index in range(12)])))
    settle()
    assert page.count_label.text() == "12 files"
    controller.close_folder()
    settle()
    assert page.count_label.text() == "0 files"
    assert count_text(537) == "537 files"


def test_a_page_needs_one_section_per_entry(controller):
    with pytest.raises(ValueError):
        OverviewPage(controller, lambda made: [StubSection(made)])


# --------------------------------------------------------------------------
# Undo
# --------------------------------------------------------------------------

def test_undo_shows_only_after_a_mass_edit_and_puts_it_back(page, controller):
    assert page.undo_button.isHidden()
    before = controller.entry("a.mkv").brightness
    controller.apply_brightness_to(["a.mkv", "b.mkv"], 185)
    settle()
    assert not page.undo_button.isHidden()
    assert page.undo_button.text() == "↶ Undo (2 files)"
    assert page.undo_button.toolTip() == UNDO_TOOLTIP["brightness"].format(files="2 files")
    page.undo_button.click()
    settle()
    assert controller.entry("a.mkv").brightness == before
    assert page.undo_button.isHidden()


def test_ctrl_z_undoes_the_last_mass_edit_from_inside_a_section(page, controller):
    controller.set_time_ranges_of({"a.mkv": [("0:10", "1:00")]})
    settle()
    assert page.undo_button.text() == "↶ Undo (1 file)"
    assert page.undo_button.toolTip() == UNDO_TOOLTIP["time_ranges"].format(files="1 file")
    QTest.keyClick(page.sections()[2], Qt.Key.Key_Z, Qt.KeyboardModifier.ControlModifier)
    assert controller.entry("a.mkv").time_ranges is None
    assert page.undo_button.isHidden()


def test_another_folder_has_nothing_to_undo(page, controller, tmp_project):
    controller.apply_brightness_to(["a.mkv"], 185)
    settle()
    controller.open_folder(str(tmp_project(["x.mkv"])))
    settle()
    assert page.undo_button.isHidden()


def test_undo_says_when_it_puts_back_a_redetect(page, controller):
    controller.redetect_time_ranges(["a.mkv", "b.mkv"])
    settle()
    assert page.undo_button.text() == "↶ Undo (2 files)"
    assert page.undo_button.toolTip() == UNDO_TOOLTIP["redetect"].format(files="2 files")
