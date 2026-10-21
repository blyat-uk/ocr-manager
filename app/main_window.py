"""The workbench window (plan 3B, ruling C10): top bar, banners, the review
queue / stage / inspector body (or the open-folder empty state), and the
activity strip.

Kept from today's window (current-app inventory): the folder picker,
QSettings("OCRManager", "OCRTool") "window/geometry", Ctrl+Q, and the
startup dependency check -- shown as a non-modal banner rather than a
message box, with today's texts. New: drag-and-drop of a folder, the
remembered last folder ("project/last_path"), and folders that cannot be
opened reported in place (the open folder stays open).

Space (mark reviewed / not reviewed) and T (test OCR) are window shortcuts
for the selected file. They act while focus is on the queue, a stage page or
a non-interactive area, and step aside while the focused widget uses keys
itself (buttons, check boxes, text and number inputs, combo boxes, sliders,
item views): Space then presses the focused button, and a settings sheet can
never flip a hidden file's review. ↑/↓ stay with the queue (plan 3C's crop
canvas nudges with the arrows).

`report_unexpected_error` is where `python -m app`'s excepthook sends an
exception raised in a slot: the Pipeline log and a dismissible banner.

"⚙ Folder settings" opens the sheet of plan 3B Task 4
(`open_folder_settings`). It belongs to reviewing, so it never covers the
Run view: opening it switches back to Review mode, and switching to Run
closes it. During a run the top bar hides its button anyway (B12), while
"⤓ Logs" stays.

Run (plan 3B Task 5, rulings B12, C5): "▶ Start" collects the startable
files, done ones included; when some already have their output, one Yes/No
question (default No, the window's only modal) decides whether they are
re-run -- nothing is deleted either way. A start the controller refuses
(e.g. two files writing the same output) is shown beside Start and the mode
stays. Otherwise the window switches to Run mode: the Run view replaces the
stage and inspector, the queue stays, and the top bar's Review · Run switch
goes back and forth. "⤓ Logs" and a queue row's "Open logs" open the
non-modal logs window.

Episodes (docs spec 2026-09-28): `open_path` is the one opener -- the
pickers, a drop, the command line and "Open another episode…" all go
through it, and the controller routes a video file, or a folder with one
video, to an episode. `open_folder` stays the workbench's own opener (a
folder, whatever it holds). In episode mode the queue is hidden and the
Review · Run stack gains three pages around the same review area:

    open                        -> Prepare
    Prepare: Review             -> the review area, on the flagged tab if any
    Prepare / top bar: Start    -> Working
    the run ends (on Working)   -> Done
    Done: Review                -> the review area
    Done: Try again             -> Working (a new run)
    Done: Open another episode… -> the episode picker

The top bar's switch reads Review · Working and moves between the review
area and Working (or Done once the run has ended). Starting over an
existing output (`zh/<stem>.zh.ass` by default) asks first, like the
folder's overwrite question; nothing is deleted either way. Ctrl+O opens
an episode, Ctrl+Shift+O a folder; Space and T act on the episode's file. A
folder looks and behaves exactly as before.

The Overview (app/views/overview.py, a folder's only) is every file's crop,
brightness and time ranges on one page: the top bar's "▦ Overview" opens it
in place of the review area, and hides the queue too -- the page lists every
file itself and wants the width. It is built on first open (a folder of 540
files does not pay for it at startup) and appended to the Review · Run stack
after the episode pages, so the switch's indices stay the stack's. Clicking
a file there selects it in the queue, switches to the matching Stage tab and
closes the page; ✕, Esc and the top-bar button close it too. Every other way
off the review page (Start, the Review · Run switch, Folder settings,
opening or closing a folder) leaves it the same way, through `_show_page` or
`set_mode`: its sections stop, the queue comes back, the button untoggles.
While it shows, Space and T are off -- they would act on a queue selection
the user cannot see.
"""
from __future__ import annotations

import logging
import os
import shutil
from collections.abc import Callable

from PyQt6.QtCore import QByteArray, Qt
from PyQt6.QtGui import QAction, QGuiApplication, QKeySequence
from PyQt6.QtWidgets import (
    QAbstractButton,
    QAbstractItemView,
    QAbstractSlider,
    QAbstractSpinBox,
    QApplication,
    QComboBox,
    QHBoxLayout,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QPlainTextEdit,
    QStackedWidget,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from app.controller import ProjectController, UnsupportedProjectVersion
from app.engine import engine_problem
from app.logbook import PIPELINE_LOG
from app.state_text import can_mark_reviewed, can_run_proof
from app.theme import tokens
from app.views.activity import ActivityStrip
from app.views.banner import Banner
from app.views.episode import DoneView, PrepareView, WorkingView
from app.views.folder_settings import FolderSettingsSheet
from app.views.inspector import Inspector
from app.views.logs import LogsWindow
from app.views.open_folder import (
    EpisodePicker,
    FolderPicker,
    OpenFolderView,
    app_settings,
    last_dir,
    path_from_mime,
    record_recent,
    remember_path,
)
from app.views.overview import OverviewPage
from app.views.overview import overview_lists as real_overview_lists
from app.views.queue import FILTER_ALL, QueueView
from app.views.run_view import RunView
from app.views.stage import Stage, StageTab, placeholder_tabs
from app.views.topbar import APP_NAME, TopBar

logger = logging.getLogger(__name__)

GEOMETRY_KEY = "window/geometry"
# The window's first-run size, in mockup pixels: a window twice the scale
# needs twice the room to show the same rail, stage and inspector. Geometry
# the user set themselves is restored verbatim and never scaled.
DEFAULT_SIZE = (1440, 900)
REQUIRED_TOOLS = ("ffmpeg", "ffprobe")
# Files warmed ahead of the queue's cursor on every selection
# (ProjectController.set_view_file -> AutoPilot.boost_warm). Eight covers a
# run of fast Down-arrows: a file's strips take 2-4 s to decode on a 4K
# source, and reviewing one takes longer than that.
WARM_LOOKAHEAD = 8
OPEN_FAILED_TITLE = "Could not open this folder"
SAVE_FAILED_TITLE = "Not saved"
CRASH_TITLE = "Something went wrong — details are in Logs (Pipeline)."
NEWER_VERSION_TEXT = ("This folder was saved by a newer version of OCR Manager (project version {version}). "
                      "Update the app to open it.")
EXPECTED_OPEN_ERRORS = (UnsupportedProjectVersion, OSError, ValueError)
MODE_REVIEW, MODE_RUN = 0, 1
OVERWRITE_TITLE = "Replace existing subtitles?"
OVERWRITE_TEXT = "{n} file(s) already have subtitles. Re-run and replace them when their new output is ready?"
EPISODE_OVERWRITE_TEXT = "{output} already exists. Replace it when the new one is ready?"
# PrepareView.flagged_field() -> the Stage tab a flagged episode's review opens on.
FLAGGED_TABS = {"crop": "Crop", "brightness": "Brightness", "ranges": "Time ranges"}
NOTHING_TO_RUN = "Nothing to run — the files you picked already have subtitles."
RUN_STOP_TITLE = "A run is in progress"
RUN_OPEN_TEXT = "Stop it and open the other folder?"
RUN_QUIT_TEXT = "Stop it and quit?"
BLOCKED_SAVE_TITLE = "Settings were not saved"
BLOCKED_SAVE_TEXT = ("This folder's .ocr.json could not be written, so nothing you changed in this session is "
                     "on disk. Close anyway?")


def dependency_problems() -> list[tuple[str, str]]:
    """(title, text) per missing dependency, in today's words (main.py
    check_dependencies): the tools on PATH, the bit-exact video backend, and,
    in a portable bundle, the OCR engine (`app.engine.engine_problem`)."""
    problems = []
    engine = engine_problem()
    if engine is not None:
        problems.append(engine)
    missing = [tool for tool in REQUIRED_TOOLS if not shutil.which(tool)]
    if missing:
        problems.append(("Missing Dependencies",
                         f"Required tools not found in PATH:\n{', '.join(missing)}\n\n"
                         f"Please install them before using this application."))
    from videocr import pyav_adapter
    if not pyav_adapter.PYAV_AVAILABLE:
        problems.append(("Video backend degraded",
                         "PyAV is not available, so video will be decoded by a fallback "
                         "backend that is not bit-exact and estimates timestamps.\n\n"
                         "Fix it with:\n"
                         "    .venv/bin/pip install -U --only-binary=:all: av\n\n"
                         f"Import error: {pyav_adapter.PYAV_IMPORT_ERROR}"))
    return problems


KEY_CONSUMERS = (QAbstractButton, QLineEdit, QTextEdit, QPlainTextEdit, QAbstractSpinBox, QComboBox,
                 QAbstractSlider, QAbstractItemView)


def consumes_keys(widget: QWidget | None) -> bool:
    """A focused widget that handles Space or letters itself: the Space and T
    shortcuts step aside for it."""
    return isinstance(widget, KEY_CONSUMERS)


def _open_error_text(path: str, exc: Exception) -> str:
    if isinstance(exc, UnsupportedProjectVersion):
        return NEWER_VERSION_TEXT.format(version=exc.version)
    if isinstance(exc, NotADirectoryError):
        return f"{path} is not a folder."
    return str(exc) or f"{type(exc).__name__} while opening {path}"


class MainWindow(QMainWindow):
    def __init__(self, controller: ProjectController | None = None,
                 tabs_factory: Callable[[ProjectController], list[StageTab]] = placeholder_tabs,
                 overview_lists: Callable[[ProjectController], list[QWidget]] | None = None):
        super().__init__()
        self.controller = controller if controller is not None else ProjectController(parent=self)
        self._closing = False               # the close was confirmed: never ask its questions twice
        self.setWindowTitle(APP_NAME)
        self.setAcceptDrops(True)
        self._episode_mode = False
        # The Overview's sections (None: the real ones); its page is built on first open.
        self._overview_lists = overview_lists if overview_lists is not None else real_overview_lists
        self.overview_page: OverviewPage | None = None
        self._overview_shown = False
        self._picker = FolderPicker(self)
        self._picker.chosen.connect(self.open_path)
        self._episode_picker = EpisodePicker(self)
        self._episode_picker.chosen.connect(self.open_path)

        central = QWidget()
        column = QVBoxLayout(central)
        column.setContentsMargins(0, 0, 0, 0)
        column.setSpacing(0)
        self.topbar = TopBar(self.controller)
        column.addWidget(self.topbar)
        self.dependency_banner = Banner()
        self.error_banner = Banner()
        self.crash_banner = Banner()
        for banner in (self.dependency_banner, self.error_banner, self.crash_banner):
            column.addWidget(banner)

        self.centre = QStackedWidget()
        self.open_view = OpenFolderView()
        self.queue = QueueView(self.controller)
        self.stage = Stage(self.controller, tabs_factory(self.controller))
        self.inspector = Inspector(self.controller, self.stage)
        self.run_view = RunView(self.controller)
        self.logs_window: LogsWindow | None = None
        workbench = QWidget()
        body = QHBoxLayout(workbench)
        body.setContentsMargins(0, 0, 0, 0)
        body.setSpacing(0)
        body.addWidget(self.queue)
        self.review_area = QWidget()
        review = QHBoxLayout(self.review_area)
        review.setContentsMargins(0, 0, 0, 0)
        review.setSpacing(0)
        review.addWidget(self.stage, 1)
        review.addWidget(self.inspector)
        # The episode's own screens (docs spec 2026-09-28). They share the
        # Review · Run stack with the workbench's two pages rather than
        # getting a stack of their own, so the review area never has to be
        # re-parented: a folder only ever shows pages 0 and 1, an episode the
        # review area and these three.
        self.prepare_view = PrepareView(self.controller)
        self.working_view = WorkingView(self.controller)
        self.done_view = DoneView(self.controller)
        self.modes = QStackedWidget()                    # Review · Run: what sits right of the queue
        for page in (self.review_area, self.run_view, self.prepare_view, self.working_view, self.done_view):
            self.modes.addWidget(page)
        body.addWidget(self.modes, 1)
        self.workbench = workbench
        self.centre.addWidget(self.open_view)
        self.centre.addWidget(workbench)
        column.addWidget(self.centre, 1)
        self.activity_strip = ActivityStrip(self.controller)
        column.addWidget(self.activity_strip)
        self.setCentralWidget(central)
        self.folder_settings = FolderSettingsSheet(self.controller, central, anchor=self.centre)

        self._connect()
        self.quit_action = self._shortcut("Quit", "Ctrl+Q", self.close)
        self.open_action = self._shortcut("Open episode…", "Ctrl+O", self.choose_episode)
        self.open_folder_action = self._shortcut("Open folder…", "Ctrl+Shift+O", self.choose_folder)
        self.review_action = self._shortcut("Mark reviewed", "Space", self.inspector.toggle_reviewed)
        self.proof_action = self._shortcut("Test OCR", "T", lambda: self.inspector.run_proof_for(self._current_file()))
        app = QApplication.instance()
        if app is not None:
            app.focusChanged.connect(self._sync_actions)
        self._restore_geometry()
        self._check_dependencies()
        if self.controller.project is not None:          # a controller that already has a folder open
            self.inspector.adopt_open_project()
            self.queue.rebuild()
            name = self.controller.episode_name()
            project = self.controller.project
            self._on_project_opened(project.path if name is None else os.path.join(project.path, name))
        self._sync_actions()

    def _shortcut(self, text: str, keys: str, slot) -> QAction:
        action = QAction(text, self)
        action.setShortcut(QKeySequence(keys))
        action.setShortcutContext(Qt.ShortcutContext.WindowShortcut)
        action.triggered.connect(lambda _checked=False: slot())
        self.addAction(action)
        return action

    def _connect(self) -> None:
        controller = self.controller
        controller.project_opened.connect(self._on_project_opened)
        controller.project_closed.connect(self._on_project_closed)
        controller.save_failed.connect(lambda message: self.error_banner.show_message(SAVE_FAILED_TITLE, message,
                                                                                      "bad"))
        controller.project_saved.connect(self._on_project_saved)
        for signal in (controller.project_opened, controller.project_closed, controller.files_changed,
                       controller.file_changed, controller.proof_started, controller.proof_finished):
            signal.connect(self._sync_actions)
        self.queue.selection_changed.connect(self._on_selection_changed)
        self.queue.proof_requested.connect(self.inspector.run_proof_for)
        self.queue.logs_requested.connect(self.open_logs)
        self.inspector.tab_requested.connect(self._on_tab_requested)
        self.topbar.open_requested.connect(self._choose_another)
        self.topbar.overview_requested.connect(self.toggle_overview)
        self.topbar.folder_settings_requested.connect(self.open_folder_settings)
        self.folder_settings.closed.connect(lambda: self.queue.setFocus(Qt.FocusReason.OtherFocusReason))
        self.topbar.logs_requested.connect(lambda: self.open_logs(None))
        self.topbar.start_requested.connect(self.start_run)
        self.topbar.mode_changed.connect(self.set_mode)
        self.open_view.choose_requested.connect(self.choose_folder)
        self.open_view.choose_episode_requested.connect(self.choose_episode)
        self.open_view.open_recent_requested.connect(self.open_path)
        self.prepare_view.review_requested.connect(self.show_episode_review)
        self.prepare_view.start_requested.connect(self.start_run)
        self.done_view.review_requested.connect(self.show_episode_review)
        self.done_view.retry_requested.connect(self.start_run)
        self.done_view.open_another_requested.connect(self.choose_episode)
        controller.run_changed.connect(self._on_run_changed)

    # --- folders --------------------------------------------------------------------------

    def _run_in_progress(self) -> bool:
        snapshot = self.controller.run_snapshot()
        return snapshot is not None and not snapshot.finished

    def _ask(self, title: str, text: str) -> bool:
        """One Yes/No question, default No, in the style of the overwrite
        prompt (the window's only modals)."""
        answers = QMessageBox.StandardButton
        return QMessageBox.question(self, title, text, answers.Yes | answers.No,
                                    answers.No) == answers.Yes

    def _may_stop_the_run(self, text: str) -> bool:
        """True to go ahead: no run is on, or the user agreed to stop it. The
        run is then stopped cooperatively and the stop is logged, rather than
        vanishing with the folder's jobs (close_folder cancels everything)."""
        if not self._run_in_progress():
            return True
        if not self._ask(RUN_STOP_TITLE, text):
            return False
        self.controller.append_log(PIPELINE_LOG, f"\nRun stopped: {text}\n")
        logger.info("stopping the run: %s", text)
        self.controller.stop_run()
        return True

    def open_folder(self, path: str) -> None:
        """Open `path`. A folder that cannot be opened (an unsupported project
        version, not a directory, ...) is reported in place: inline in the
        empty state, or as a banner while another folder stays open.

        Opening a folder closes the open one, which cancels its jobs -- the
        running OCR among them. The project block is a one-click folder
        picker sitting exactly where the run status prints, and Ctrl+O and a
        dropped folder do the same, so a run is never lost to one click:
        stopping it takes one question first."""
        self._open(self.controller.open_folder, path)

    def open_path(self, path: str) -> None:
        """Open whatever `path` is: a video file, or a folder with exactly one
        video, as an episode; any other folder as the workbench. Failures are
        reported as open_folder reports them."""
        self._open(self.controller.open_path, path)

    def _open(self, opener: Callable[[str], None], path: str) -> None:
        if not self._may_stop_the_run(RUN_OPEN_TEXT):
            return
        try:
            opener(path)
        except Exception as exc:                     # reported to the user, never raised into Qt
            if not isinstance(exc, EXPECTED_OPEN_ERRORS):
                logger.exception("could not open %s", path)
            message = _open_error_text(path, exc)
            if self.controller.project is None:
                self.open_view.show_error(message)
                self.open_view.refresh_recents()     # a recent that is gone leaves the list
            else:
                self.error_banner.show_message(OPEN_FAILED_TITLE, message, "bad")

    def choose_folder(self) -> None:
        self._picker.pick(last_dir())

    def choose_episode(self) -> None:
        self._episode_picker.pick(last_dir())

    def _choose_another(self) -> None:
        """The top bar's project block: another of what is open."""
        if self._episode_mode:
            self.choose_episode()
        else:
            self.choose_folder()

    def _on_project_opened(self, path: str) -> None:
        name = self.controller.episode_name()
        remember_path(path)
        record_recent(path, episode=name is not None,
                      count=None if name is not None else len(self.controller.names()))
        self.setWindowTitle(f"{APP_NAME} — {os.path.basename(path) or path}")
        self.open_view.clear_error()
        if self.error_banner.title() != SAVE_FAILED_TITLE:
            self.error_banner.hide()      # an open failure is over; a warning about unsaved work is not
        self.centre.setCurrentWidget(self.workbench)
        self._episode_mode = name is not None
        self.queue.setVisible(not self._episode_mode)
        if self._episode_mode:
            self._enter_episode(name)
            return
        self.set_mode(MODE_REVIEW)
        self.queue.setFocus(Qt.FocusReason.OtherFocusReason)

    def _enter_episode(self, name: str) -> None:
        """Every view on the episode's one file, then Preparing."""
        self.controller.set_view_file(name, [name])
        self.stage.set_file(name)
        self.inspector.set_file(name)
        for view in (self.prepare_view, self.working_view, self.done_view):
            view.set_file(name)
        self._show_page(self.prepare_view)
        self.prepare_view.setFocus(Qt.FocusReason.OtherFocusReason)

    def _on_project_saved(self) -> None:
        """The next successful save takes the "Not saved" banner down: a
        banner nothing but ✕ can clear goes on saying the folder is unsaved
        long after it was written."""
        if self.error_banner.title() == SAVE_FAILED_TITLE:
            self.error_banner.hide()

    def _on_project_closed(self) -> None:
        self.setWindowTitle(APP_NAME)
        self.open_view.refresh_recents()
        self.centre.setCurrentWidget(self.open_view)
        self._episode_mode = False
        self.queue.show()
        self.set_mode(MODE_REVIEW)

    def _on_selection_changed(self, name) -> None:
        # Before the views ask for their pixels: the frames and strips of the
        # file being left are not worth a worker any more (see
        # ProjectController.set_view_file), and the view cache should warm the
        # files this selection is heading towards rather than the folder's
        # first episodes -- the queue's VISIBLE order, so a filter gives the
        # handful the user is actually walking through.
        self.controller.set_view_file(name, self._upcoming(name))
        self.stage.set_file(name)
        self.inspector.set_file(name)
        self._sync_actions()

    def _upcoming(self, name) -> list[str]:
        """`name` and the WARM_LOOKAHEAD files after it in the queue's visible
        order: what Down-arrow will land on next.

        Falls back to the selection alone when it is not in the filter (the
        row that was just skipped or marked done, whose filter is about to
        drop it), so warming still favours what is on screen."""
        if not name:
            return []
        visible = self.queue.visible_names()
        if name not in visible:
            return [name]
        start = visible.index(name)
        return visible[start:start + 1 + WARM_LOOKAHEAD]

    def _sync_actions(self, *_args) -> None:
        """Space and T act on the selected file; neither while the focused
        widget consumes keys, Space not while the file is PENDING or a value
        it needs is missing, and T not while that file's proof is already
        running or its metadata has not been read (ruling C4: T and the
        inspector's "T run" button are one command). Neither while the
        Overview shows: the queue and its selection are hidden behind it."""
        name = self._current_file()
        has_file = name is not None and name in self.controller.names() and not self._overview_shown
        focused = QApplication.focusWidget()
        editing = consumes_keys(focused) or self.folder_settings.contains_focus(focused)
        entry = self.controller.entry(name) if has_file else None
        self.proof_action.setEnabled(has_file and not editing and not self.controller.proof_pending(name)
                                     and can_run_proof(entry))
        self.review_action.setEnabled(has_file and not editing and can_mark_reviewed(entry))

    def _current_file(self) -> str | None:
        """The file Space and T act on: the episode's, else the queue's selection."""
        return self.controller.episode_name() if self._episode_mode else self.queue.selected()

    def report_unexpected_error(self, text: str) -> None:
        """An exception nothing handled (see app/__main__.py's excepthook): its
        traceback goes to the Pipeline log and a dismissible banner says so."""
        self.controller.append_log(PIPELINE_LOG, f"Unexpected error:\n{text}")
        self.crash_banner.show_message(CRASH_TITLE, "", "bad")

    def _on_tab_requested(self, title: str) -> None:
        index = self.stage.index_of(title)
        if index is not None:
            self.stage.set_current(index)

    # --- the Overview -----------------------------------------------------------------------

    def overview_open(self) -> bool:
        return self._overview_shown

    def _overview(self) -> OverviewPage:
        """The page, built the first time it is asked for and kept."""
        if self.overview_page is None:
            page = OverviewPage(self.controller, self._overview_lists)
            page.file_requested.connect(self.open_in_tab)
            page.close_requested.connect(self.close_overview)
            self.modes.addWidget(page)          # appended: set_mode's indices are the stack's
            self.overview_page = page
        return self.overview_page

    def toggle_overview(self) -> None:
        """The top bar's "▦ Overview": opens the page, or closes it when open."""
        if self._overview_shown:
            self.close_overview()
        else:
            self.open_overview()

    def open_overview(self) -> None:
        """Every file of the folder at a glance, in place of the review area
        and the queue. A folder's only, and never during a run (the top bar
        hides its button then); the Folder settings sheet, which would cover
        it, closes."""
        if (self.controller.project is None or self._episode_mode or self._run_in_progress()
                or self._overview_shown):
            return
        page = self._overview()
        self.folder_settings.close_sheet()
        self.queue.hide()
        self._show_page(page)
        self._overview_shown = True
        page.set_active(True)
        page.take_focus()
        self.topbar.set_overview_on(True)
        self._sync_actions()

    def close_overview(self) -> None:
        """Back to the review area (`_show_page` does the leaving)."""
        if not self._overview_shown:
            return
        self._show_page(self.review_area)
        self.queue.setFocus(Qt.FocusReason.OtherFocusReason)

    def _leave_overview(self) -> None:
        """The Overview's half of switching to any other page, called before
        the switch: its sections stop working, the queue comes back and the
        top-bar button untoggles."""
        if not self._overview_shown:
            return
        self._overview_shown = False
        self.overview_page.set_active(False)
        self.queue.setVisible(not self._episode_mode)
        self.topbar.set_overview_on(False)
        self._sync_actions()

    def open_in_tab(self, name: str, title: str) -> None:
        """A file clicked in the Overview, in the review tab `title`.

        The file is selected first -- through the queue, so the stage, the
        inspector and the view cache follow as for any selection -- and the
        tab switched after: the Brightness tab boosts the gallery lines of
        the file it holds when it is activated. A queue filter that hides
        the file goes back to All, or the queue would show no row selected."""
        if name in self.queue.names():
            if name not in self.queue.visible_names():
                self.queue.set_filter(FILTER_ALL)
            self.queue.select(name)
        index = self.stage.index_of(title)
        if index is not None:
            self.stage.set_current(index)
        self.close_overview()

    # --- later tasks ----------------------------------------------------------------------

    def open_folder_settings(self) -> None:
        """The Folder settings sheet (plan 3B Task 4), over the review
        layout: it never covers the Run view (an episode's Working and Done
        screens included; Preparing may stay under it)."""
        if not (self._episode_mode and self.modes.currentWidget() is self.prepare_view):
            self.set_mode(MODE_REVIEW)
        self.folder_settings.open()

    # --- run and logs -----------------------------------------------------------------------

    def mode(self) -> int:
        """MODE_RUN while a run's screen shows (the Run view, or an episode's
        Working or Done), else MODE_REVIEW."""
        return MODE_RUN if self.modes.currentWidget() in self._run_pages() else MODE_REVIEW

    def _run_pages(self) -> tuple[QWidget, ...]:
        return (self.run_view, self.working_view, self.done_view)

    def set_mode(self, mode: int) -> None:
        """MODE_REVIEW (stage + inspector) or MODE_RUN (the Run view; for an
        episode, Working while its run is on and Done after it). The Folder
        settings sheet belongs to Review, so Run closes it. Either leaves
        the Overview."""
        if not self._episode_mode:
            self._leave_overview()
            if mode == MODE_RUN:
                self.folder_settings.close_sheet()
            self.modes.setCurrentIndex(mode)
            self.topbar.set_mode(mode)
            return
        if mode != MODE_RUN:
            self._show_page(self.review_area)
        elif self._run_in_progress() or self.controller.run_snapshot() is None:
            self._show_page(self.working_view)
        else:
            self._show_done()

    # --- the episode's screens --------------------------------------------------------------

    def episode_page(self) -> str | None:
        """"prepare", "review", "working" or "done"; None with a folder (or
        nothing) open."""
        if not self._episode_mode:
            return None
        pages = {self.prepare_view: "prepare", self.review_area: "review", self.working_view: "working",
                 self.done_view: "done"}
        return pages.get(self.modes.currentWidget())

    def _show_page(self, page: QWidget) -> None:
        if page is not self.overview_page:
            self._leave_overview()
        if page in self._run_pages():
            self.folder_settings.close_sheet()
        self.modes.setCurrentWidget(page)
        self.topbar.set_mode(MODE_RUN if page in self._run_pages() else MODE_REVIEW)

    def _show_done(self) -> None:
        self.done_view.set_file(self.controller.episode_name())
        self.done_view.reload()
        self._show_page(self.done_view)

    def show_episode_review(self) -> None:
        """The review area on the episode's file, on the tab its flag is
        about when it is flagged (the tab otherwise stays where it was)."""
        title = FLAGGED_TABS.get(self.prepare_view.flagged_field())
        index = self.stage.index_of(title) if title else None
        if index is not None:
            self.stage.set_current(index)
        self._show_page(self.review_area)

    def _on_run_changed(self) -> None:
        """An episode run that ended while Working was on screen moves on to
        Done; anywhere else the switch gets there. A run that starts closes
        the Overview, whose button the top bar hides during a run (Start
        switches to the Run view anyway; this holds however a run began)."""
        if self._overview_shown and self._run_in_progress():
            self.close_overview()
        if not self._episode_mode or self.modes.currentWidget() is not self.working_view:
            return
        snapshot = self.controller.run_snapshot()
        if snapshot is not None and snapshot.finished:
            self._show_done()

    def _start_episode(self) -> None:
        """Start the episode's file (done included). An existing output is
        asked about first, and kept on No; either way nothing is deleted --
        the run replaces it only when the new one is ready."""
        controller = self.controller
        name = controller.episode_name()
        self.topbar.clear_start_error()
        if name is None or name not in controller.startable_files(include_done=True):
            return
        if controller.is_done(name):
            output = controller.output_label(name)
            if not self._ask(OVERWRITE_TITLE, EPISODE_OVERWRITE_TEXT.format(output=output)):
                return
        try:
            controller.start_run([name])
        except (ValueError, RuntimeError) as exc:
            self.topbar.show_start_error(str(exc))
            return
        self.working_view.reset()
        self._show_page(self.working_view)

    def start_run(self) -> None:
        """Start the startable files. Done files are asked about first; on No
        they stay out of the run (ruling C5: nothing is deleted)."""
        controller = self.controller
        if controller.project is None:
            return
        # Start does not take focus, so an edit still pending in the sheet
        # would otherwise commit only when Run closes it -- after the run
        # snapshotted the old value (its OCR language and output path).
        self.folder_settings.commit_pending()
        if self._episode_mode:
            self._start_episode()
            return
        self.topbar.clear_start_error()
        names = controller.startable_files(include_done=True)
        replace = controller.files_needing_overwrite(names)
        if replace:
            answers = QMessageBox.StandardButton
            reply = QMessageBox.question(self, OVERWRITE_TITLE, OVERWRITE_TEXT.format(n=len(replace)),
                                         answers.Yes | answers.No, answers.No)
            if reply != answers.Yes:
                names = [name for name in names if name not in set(replace)]
        if not names:
            if replace:                                  # every file was declined: say so instead of nothing
                self.topbar.show_start_error(NOTHING_TO_RUN)
            return
        try:
            controller.start_run(names)
        except (ValueError, RuntimeError) as exc:        # e.g. two files write the same output
            self.topbar.show_start_error(str(exc))
            return
        self.set_mode(MODE_RUN)

    def open_logs(self, key: str | None = None) -> None:
        """Show the logs window (one per window), at `key`'s section when given."""
        if self.logs_window is None:
            self.logs_window = LogsWindow(self.controller, self)
        self.logs_window.show()
        self.logs_window.raise_()
        self.logs_window.activateWindow()
        if key is not None:
            self.logs_window.show_key(key)

    # --- drag and drop --------------------------------------------------------------------

    def dragEnterEvent(self, event) -> None:
        if path_from_mime(event.mimeData()) is not None:
            event.acceptProposedAction()
        else:
            event.ignore()

    def dragMoveEvent(self, event) -> None:
        self.dragEnterEvent(event)

    def dropEvent(self, event) -> None:
        path = path_from_mime(event.mimeData())
        if path is None:
            event.ignore()
            return
        event.acceptProposedAction()
        self.open_path(path)

    # --- window state ---------------------------------------------------------------------

    def _restore_geometry(self) -> None:
        geometry = app_settings().value(GEOMETRY_KEY)
        if isinstance(geometry, QByteArray) and self.restoreGeometry(geometry):
            return
        width, height = (tokens.px(value) for value in DEFAULT_SIZE)
        screen = QGuiApplication.primaryScreen()
        if screen is not None:
            available = screen.availableGeometry()
            width, height = min(width, available.width()), min(height, available.height())
        self.resize(width, height)

    def _check_dependencies(self) -> None:
        problems = dependency_problems()
        if problems:
            self.dependency_banner.show_message(" · ".join(title for title, _text in problems),
                                                "\n\n".join(text for _title, text in problems), "warn")

    def closeEvent(self, event) -> None:
        """Quitting stops whatever is running, so it asks the same questions
        opening another folder does: once, and only while there is something
        to lose."""
        if not self._closing:
            if not self._may_stop_the_run(RUN_QUIT_TEXT):
                event.ignore()
                return
            if self.controller.save_blocked and not self._ask(BLOCKED_SAVE_TITLE, BLOCKED_SAVE_TEXT):
                event.ignore()
                return
            self._closing = True
        app_settings().setValue(GEOMETRY_KEY, self.saveGeometry())
        if self.logs_window is not None:
            self.logs_window.close()
        # The shutdown below waits (up to its timeout) for running jobs to
        # notice their cancel; the window goes away first rather than sit
        # frozen on screen for those seconds.
        self.hide()
        self.run_view.shutdown()
        self.controller.shutdown()
        event.accept()
