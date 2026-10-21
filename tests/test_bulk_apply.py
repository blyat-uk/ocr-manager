"""Bulk edits: one brightness or one crop box for every file of the folder
(core.jobs.apply.apply_brightness_to_all / apply_crop_to_all), and the
Overview's mass edits of the files the user chose: one brightness
(apply_brightness_to, its paste), each file its own time ranges
(set_time_ranges_of, its mass drag), handing time ranges back to detection
(clear_time_ranges, its re-detect), and putting back what any of them
replaced (restore_values, its undo).

Pinned here:
- the targets are the file the user is on plus every file not skipped;
- each target gets the value as MANUAL; nothing else about it changes (the
  other field, time ranges, evidence);
- the file the user is on is reviewed exactly as a single edit reviews it;
  another file keeps a REVIEWED mark and is never MARKED reviewed by a bulk
  edit it was not looking at;
- a crop is cut to fit each file's own frame, and a file whose box was cut
  is flagged and not left reviewed;
- a paste writes exactly the files chosen, skipped or not, each like a bulk
  edit's other targets, and leaves a value detection could never replace
  anyway as it is;
- a mass time-range edit does the same with each file's own ranges;
- a re-detect drops each file's ranges and its review mark: nobody has seen
  what detection will write;
- an undo puts back exactly the value a file had, source and all, and the
  review mark a re-detect dropped.
"""
from __future__ import annotations

import pytest

from core.detect.crop import FLAG_LOW_AGREEMENT
from core.jobs.apply import (
    FLAG_CROP_CLAMPED,
    apply_brightness_to,
    apply_brightness_to_all,
    apply_crop_to_all,
    brightness_is_stale,
    bulk_targets,
    clear_time_ranges,
    recompute_all,
    restore_values,
    set_time_ranges_of,
)
from core.project import (
    Brightness,
    Crop,
    FileEntry,
    FolderSettings,
    Media,
    Project,
    ReviewState,
    Source,
    TimeRange,
    TimeRanges,
)

BOX = (288, 969, 1344, 61)
NEW_BOX = (300, 950, 1320, 70)
HD = Media(1920, 1080, 1200.0, 23.976)
SMALL = Media(1280, 720, 1200.0, 23.976)


IMPORTED_BRIGHTNESS = Brightness(200, Source.IMPORTED)
IMPORTED_CROP = Crop(*BOX, Source.IMPORTED)


def _entry(name: str, *, media=HD, review=ReviewState.PROPOSED, skipped=False,
           brightness=IMPORTED_BRIGHTNESS, crop=IMPORTED_CROP) -> FileEntry:
    return FileEntry(name, crop=crop, brightness=brightness, media=media, review=review, skipped=skipped,
                     time_ranges=TimeRanges([TimeRange("02:16", "18:04")], Source.IMPORTED))


def _project(*entries: FileEntry) -> Project:
    return Project(path="/proj", folder=FolderSettings(), files={e.name: e for e in entries})


def _settle(project: Project) -> None:
    recompute_all(project, pending={}, ranges_pending=False)


# --------------------------------------------------------------------------
# Targets
# --------------------------------------------------------------------------

def test_the_targets_are_every_file_not_skipped_in_name_order():
    project = _project(_entry("c.mkv"), _entry("a.mkv"), _entry("b.mkv", skipped=True))
    assert bulk_targets(project, "c.mkv") == ["a.mkv", "c.mkv"]


def test_the_file_the_user_is_on_is_a_target_even_when_skipped():
    project = _project(_entry("a.mkv", skipped=True), _entry("b.mkv"))
    assert bulk_targets(project, "a.mkv") == ["a.mkv", "b.mkv"]


# --------------------------------------------------------------------------
# Brightness
# --------------------------------------------------------------------------

def test_every_target_gets_the_brightness_as_manual():
    project = _project(_entry("a.mkv"), _entry("b.mkv"), _entry("c.mkv", skipped=True))
    assert apply_brightness_to_all(project, "a.mkv", 185) == ["a.mkv", "b.mkv"]
    for name in ("a.mkv", "b.mkv"):
        assert project.files[name].brightness == Brightness(185, Source.MANUAL)
    assert project.files["c.mkv"].brightness == Brightness(200, Source.IMPORTED)


def test_a_brightness_bulk_edit_changes_nothing_else():
    project = _project(_entry("a.mkv"), _entry("b.mkv"))
    project.files["b.mkv"].evidence["lines"] = {"crop_box": list(BOX), "samples": []}
    apply_brightness_to_all(project, "a.mkv", 185)
    other = project.files["b.mkv"]
    assert other.crop == Crop(*BOX, Source.IMPORTED)
    assert other.time_ranges == TimeRanges([TimeRange("02:16", "18:04")], Source.IMPORTED)
    assert other.evidence == {"lines": {"crop_box": list(BOX), "samples": []}}


def test_the_file_the_user_is_on_is_reviewed_as_after_keep():
    project = _project(_entry("a.mkv"), _entry("b.mkv"))
    apply_brightness_to_all(project, "a.mkv", 185)
    _settle(project)
    assert project.files["a.mkv"].review == ReviewState.REVIEWED


def test_another_file_keeps_its_review_mark_but_is_never_marked_reviewed():
    project = _project(_entry("a.mkv"), _entry("b.mkv", review=ReviewState.REVIEWED), _entry("c.mkv"))
    apply_brightness_to_all(project, "a.mkv", 185)
    _settle(project)
    assert project.files["b.mkv"].review == ReviewState.REVIEWED
    assert project.files["c.mkv"].review == ReviewState.PROPOSED


# --------------------------------------------------------------------------
# Brightness onto the files the user chose
# --------------------------------------------------------------------------

def test_a_paste_writes_the_chosen_files_skipped_or_not_as_manual():
    project = _project(_entry("a.mkv"), _entry("b.mkv", skipped=True), _entry("c.mkv"))
    assert apply_brightness_to(project, ["b.mkv", "a.mkv"], 185) == ["b.mkv", "a.mkv"]
    for name in ("a.mkv", "b.mkv"):
        assert project.files[name].brightness == Brightness(185, Source.MANUAL)
    assert project.files["c.mkv"].brightness == Brightness(200, Source.IMPORTED)


def test_a_paste_changes_nothing_else():
    project = _project(_entry("a.mkv"))
    project.files["a.mkv"].evidence["lines"] = {"crop_box": list(BOX), "samples": []}
    apply_brightness_to(project, ["a.mkv"], 185)
    entry = project.files["a.mkv"]
    assert entry.crop == Crop(*BOX, Source.IMPORTED)
    assert entry.time_ranges == TimeRanges([TimeRange("02:16", "18:04")], Source.IMPORTED)
    assert entry.evidence == {"lines": {"crop_box": list(BOX), "samples": []}}


def test_a_pasted_file_keeps_its_review_mark_but_is_never_marked_reviewed():
    project = _project(_entry("a.mkv", review=ReviewState.REVIEWED), _entry("b.mkv"))
    apply_brightness_to(project, ["a.mkv", "b.mkv"], 185)
    _settle(project)
    assert project.files["a.mkv"].review == ReviewState.REVIEWED
    assert project.files["b.mkv"].review == ReviewState.PROPOSED


def test_a_paste_leaves_a_manual_or_imported_value_that_already_matches():
    project = _project(_entry("a.mkv"), _entry("b.mkv", brightness=Brightness(200, Source.MANUAL)))
    assert apply_brightness_to(project, ["a.mkv", "b.mkv"], 200) == []
    assert project.files["a.mkv"].brightness == Brightness(200, Source.IMPORTED)
    assert project.files["b.mkv"].brightness == Brightness(200, Source.MANUAL)


def test_a_paste_turns_a_matching_detected_value_into_the_users_choice():
    project = _project(_entry("a.mkv", brightness=Brightness(185, Source.DETECTED)),
                       _entry("b.mkv", brightness=None))
    assert apply_brightness_to(project, ["a.mkv", "b.mkv"], 185) == ["a.mkv", "b.mkv"]
    assert project.files["a.mkv"].brightness == Brightness(185, Source.MANUAL)
    assert project.files["b.mkv"].brightness == Brightness(185, Source.MANUAL)


def test_a_paste_naming_a_file_not_in_the_folder_writes_nothing():
    project = _project(_entry("a.mkv"))
    with pytest.raises(KeyError):
        apply_brightness_to(project, ["a.mkv", "gone.mkv"], 185)
    assert project.files["a.mkv"].brightness == Brightness(200, Source.IMPORTED)


# --------------------------------------------------------------------------
# Time ranges, each file its own (the Overview's mass drag)
# --------------------------------------------------------------------------

def test_a_mass_range_edit_writes_each_file_its_own_ranges_as_manual():
    project = _project(_entry("a.mkv"), _entry("b.mkv", skipped=True), _entry("c.mkv"))
    written = set_time_ranges_of(project, {"a.mkv": [("03:01", "09:55")], "b.mkv": [(None, "09:00")]})
    assert written == ["a.mkv", "b.mkv"]
    assert project.files["a.mkv"].time_ranges == TimeRanges([TimeRange("03:01", "09:55")], Source.MANUAL)
    assert project.files["b.mkv"].time_ranges == TimeRanges([TimeRange(None, "09:00")], Source.MANUAL)
    assert project.files["c.mkv"].time_ranges == TimeRanges([TimeRange("02:16", "18:04")], Source.IMPORTED)


def test_a_mass_range_edit_of_the_whole_file_is_stored_as_the_users_choice():
    project = _project(_entry("a.mkv"))
    set_time_ranges_of(project, {"a.mkv": None})
    assert project.files["a.mkv"].time_ranges == TimeRanges([], Source.MANUAL)


def test_a_mass_range_edit_changes_nothing_else_and_marks_nothing_reviewed():
    project = _project(_entry("a.mkv", review=ReviewState.REVIEWED), _entry("b.mkv"))
    set_time_ranges_of(project, {"a.mkv": [("03:01", "09:55")], "b.mkv": [("03:01", "09:55")]})
    _settle(project)
    assert project.files["a.mkv"].review == ReviewState.REVIEWED
    assert project.files["b.mkv"].review == ReviewState.PROPOSED
    assert project.files["b.mkv"].brightness == Brightness(200, Source.IMPORTED)
    assert project.files["b.mkv"].crop == Crop(*BOX, Source.IMPORTED)


def test_a_mass_range_edit_leaves_a_file_already_holding_those_ranges_as_its_own():
    project = _project(_entry("a.mkv"))
    project.files["a.mkv"].time_ranges = TimeRanges([TimeRange("03:01", "09:55")], Source.MANUAL)
    assert set_time_ranges_of(project, {"a.mkv": [("03:01", "09:55")]}) == []


def test_a_mass_range_edit_naming_a_file_not_in_the_folder_writes_nothing():
    project = _project(_entry("a.mkv"))
    with pytest.raises(KeyError):
        set_time_ranges_of(project, {"a.mkv": [("03:01", "09:55")], "gone.mkv": None})
    assert project.files["a.mkv"].time_ranges == TimeRanges([TimeRange("02:16", "18:04")], Source.IMPORTED)


# --------------------------------------------------------------------------
# Time ranges handed back to detection (re-detect)
# --------------------------------------------------------------------------

def test_a_redetect_drops_each_files_ranges_whatever_their_source():
    project = _project(_entry("a.mkv"), _entry("b.mkv"), _entry("c.mkv"))
    project.files["b.mkv"].time_ranges = TimeRanges([TimeRange("0:16", "9:55")], Source.MANUAL)
    assert clear_time_ranges(project, ["b.mkv", "a.mkv"]) == ["b.mkv", "a.mkv"]
    assert project.files["a.mkv"].time_ranges is None
    assert project.files["b.mkv"].time_ranges is None
    assert project.files["c.mkv"].time_ranges == TimeRanges([TimeRange("02:16", "18:04")], Source.IMPORTED)


def test_a_redetected_file_waits_for_the_analysis_even_when_it_was_reviewed():
    project = _project(_entry("a.mkv", review=ReviewState.REVIEWED), _entry("b.mkv", review=ReviewState.REVIEWED))
    clear_time_ranges(project, ["a.mkv"])
    recompute_all(project, pending={}, ranges_pending=True)
    assert project.files["a.mkv"].review == ReviewState.PENDING           # not startable on "whole file"
    assert project.files["b.mkv"].review == ReviewState.REVIEWED


def test_a_redetect_naming_a_file_not_in_the_folder_drops_nothing():
    project = _project(_entry("a.mkv"))
    with pytest.raises(KeyError):
        clear_time_ranges(project, ["a.mkv", "gone.mkv"])
    assert project.files["a.mkv"].time_ranges is not None


# --------------------------------------------------------------------------
# Putting back what a mass edit replaced (the Overview's undo)
# --------------------------------------------------------------------------

def test_restoring_puts_back_each_value_source_and_all():
    detected = Brightness(211, Source.DETECTED)
    project = _project(_entry("a.mkv", brightness=detected), _entry("b.mkv", brightness=None))
    apply_brightness_to(project, ["a.mkv", "b.mkv"], 185)
    assert restore_values(project, "brightness", {"a.mkv": detected, "b.mkv": None}) == ["a.mkv", "b.mkv"]
    assert project.files["a.mkv"].brightness == detected
    assert project.files["b.mkv"].brightness is None


def test_restoring_ranges_puts_back_a_copy_of_what_was_there():
    project = _project(_entry("a.mkv"))
    before = TimeRanges([TimeRange("02:16", "18:04")], Source.IMPORTED)
    set_time_ranges_of(project, {"a.mkv": None})
    restore_values(project, "time_ranges", {"a.mkv": before})
    assert project.files["a.mkv"].time_ranges == before
    before.ranges.append(TimeRange("20:00", None))
    assert project.files["a.mkv"].time_ranges.ranges == [TimeRange("02:16", "18:04")]


def test_restoring_puts_back_the_review_mark_a_redetect_dropped_unless_a_flag_now_blocks_it():
    flagged = _entry("b.mkv", review=ReviewState.REVIEWED, crop=Crop(*BOX, Source.DETECTED))
    project = _project(_entry("a.mkv", review=ReviewState.REVIEWED), flagged)
    before = {name: project.files[name].time_ranges for name in ("a.mkv", "b.mkv")}
    clear_time_ranges(project, ["a.mkv", "b.mkv"])
    flagged.flags["crop"] = FLAG_LOW_AGREEMENT                            # its crop was doubted since
    restore_values(project, "time_ranges", before, reviewed=["a.mkv", "b.mkv"])
    _settle(project)
    assert project.files["a.mkv"].review == ReviewState.REVIEWED
    assert project.files["b.mkv"].review == ReviewState.FLAGGED
    assert project.files["a.mkv"].time_ranges == before["a.mkv"]


def test_restoring_writes_nothing_for_another_field_or_a_file_not_in_the_folder():
    project = _project(_entry("a.mkv"))
    with pytest.raises(ValueError):
        restore_values(project, "crop", {"a.mkv": None})
    with pytest.raises(KeyError):
        restore_values(project, "brightness", {"a.mkv": None, "gone.mkv": None})
    assert project.files["a.mkv"].brightness == Brightness(200, Source.IMPORTED)


# --------------------------------------------------------------------------
# Crop
# --------------------------------------------------------------------------

def test_every_target_gets_the_crop_as_manual():
    project = _project(_entry("a.mkv"), _entry("b.mkv"), _entry("c.mkv", skipped=True))
    assert apply_crop_to_all(project, "a.mkv", NEW_BOX) == ["a.mkv", "b.mkv"]
    for name in ("a.mkv", "b.mkv"):
        assert project.files[name].crop == Crop(*NEW_BOX, Source.MANUAL)
    assert project.files["c.mkv"].crop == Crop(*BOX, Source.IMPORTED)


def test_a_crop_bulk_edit_changes_nothing_else():
    project = _project(_entry("a.mkv"), _entry("b.mkv"))
    apply_crop_to_all(project, "a.mkv", NEW_BOX)
    other = project.files["b.mkv"]
    assert other.brightness == Brightness(200, Source.IMPORTED)
    assert other.time_ranges == TimeRanges([TimeRange("02:16", "18:04")], Source.IMPORTED)


def test_the_crop_is_cut_to_each_files_own_frame_and_the_cut_file_is_flagged():
    project = _project(_entry("a.mkv"), _entry("small.mkv", media=SMALL, review=ReviewState.REVIEWED))
    apply_crop_to_all(project, "a.mkv", NEW_BOX)
    _settle(project)
    small = project.files["small.mkv"]
    assert small.crop.x + small.crop.width <= 1280 and small.crop.y + small.crop.height <= 720
    assert small.crop.source == Source.MANUAL
    assert FLAG_CROP_CLAMPED in small.flags.get("crop", "")
    assert small.review == ReviewState.FLAGGED
    assert FLAG_CROP_CLAMPED not in project.files["a.mkv"].flags.get("crop", "")


def test_a_file_whose_box_fits_is_not_flagged_and_keeps_its_review_mark():
    project = _project(_entry("a.mkv"), _entry("b.mkv", review=ReviewState.REVIEWED), _entry("c.mkv"))
    apply_crop_to_all(project, "a.mkv", NEW_BOX)
    _settle(project)
    assert project.files["a.mkv"].review == ReviewState.REVIEWED
    assert project.files["b.mkv"].review == ReviewState.REVIEWED
    assert project.files["c.mkv"].review == ReviewState.PROPOSED
    assert not project.files["b.mkv"].flags.get("crop")


def test_a_detected_brightness_measured_on_the_old_crop_goes_stale():
    measured = _entry("b.mkv", brightness=Brightness(211, Source.DETECTED))
    measured.evidence["brightness"] = {"value": 211, "value_crop_box": list(BOX)}
    project = _project(_entry("a.mkv"), measured)
    apply_crop_to_all(project, "a.mkv", NEW_BOX)
    assert brightness_is_stale(project.files["b.mkv"]) is True
