"""From matched segments to skipped spans: core/detect/ranges/edges.py.

The original rule skipped every matched segment and kept everything else.
On "Against the Sky Supreme" that kept the studio logos before every intro
([0:00-0:16]), the ad after every outro of episodes 3-27 and the promo
between the end-of-episode sting and the ending song, and it skipped
flashbacks (dialogue) in both episodes that showed the scene. Each test
below plants one of those layouts in synthetic fingerprints and checks the
refined rule against it -- and, where the original got it wrong, that the
original (EdgeConfig(enabled=False)) still does, so the test is not
vacuous.

Fingerprints here are synthetic (hash, frame) pairs, no audio: a "material"
is a set of hashes at fixed offsets, placed in a file at some second with
10 % of its hashes dropped, the way peak picking drops some on real audio.
Runs (what discovery matched) are built by hand for the unit tests, and come
from the real discover_segments in the end-to-end test.
"""
from __future__ import annotations

import numpy as np
import pytest

from core.detect.ranges import edges
from core.detect.ranges import fingerprint as fp
from core.detect.ranges import pipeline as pl
from core.detect.ranges.config import DSPConfig, EdgeConfig, MatchConfig, RangesConfig

FPS = DSPConfig().frames_per_sec
CFG = RangesConfig(match=MatchConfig(min_length_sec=30.0))   # the app's folder default
OFF = RangesConfig(match=CFG.match, edges=EdgeConfig(enabled=False))


class Corpus:
    """Files laid out as consecutive parts: a shared material or unique filler."""

    def __init__(self, seed: int):
        self.rng = np.random.default_rng(seed)
        self.files: list[np.ndarray] = []
        self.durations: list[float] = []
        self.layouts: list[list[tuple[str, float, float]]] = []   # (part name, start, end) seconds
        self._base = 1

    def material(self, seconds: float, density: int = 20) -> tuple[np.ndarray, np.ndarray, float]:
        n = int(seconds * density)
        hashes = self.rng.integers(self._base, self._base + 10**8, n)
        self._base += 10**8
        frames = np.sort(self.rng.integers(0, int(seconds * FPS), n))
        return hashes, frames, seconds

    def file(self, *parts) -> int:
        """parts: (name, material) or (name, seconds) for unique filler."""
        pairs, layout, at = [], [], 0.0
        for name, part in parts:
            if not isinstance(part, tuple):
                part = self.material(float(part))
            hashes, frames, seconds = part
            keep = self.rng.random(hashes.size) < 0.9
            pairs.append(np.stack([hashes[keep], frames[keep] + int(at * FPS)], axis=1))
            layout.append((name, at, at + seconds))
            at += seconds
        self.files.append(np.concatenate(pairs).astype(np.int64))
        self.durations.append(at)
        self.layouts.append(layout)
        return len(self.files) - 1

    def span(self, f: int, name: str) -> tuple[float, float]:
        return next((a, b) for part, a, b in self.layouts[f] if part == name)

    def prepared(self) -> pl.PreparedFingerprints:
        return pl.prepare_fingerprints(self.files, CFG)


def segment(*spans: tuple[int, float, float]) -> pl.Segment:
    """A discovered segment matched at (file, start_sec, end_sec) in each file."""
    matches = tuple(pl.SegmentMatch(f, int(a * FPS), int(b * FPS), a, b, 0.5) for f, a, b in spans)
    return pl.Segment(pivot=spans[0][0], candidate=spans[1][0] if len(spans) > 1 else spans[0][0],
                      start_frame=0, end_frame=int((spans[0][2] - spans[0][1]) * FPS),
                      duration_sec=spans[0][2] - spans[0][1], matches=matches)


def matched(corpus: Corpus, name: str, files) -> pl.Segment:
    return segment(*((f, *corpus.span(f, name)) for f in files))


def keep(corpus: Corpus, segments, cfg=CFG) -> dict[int, list[tuple[str | None, str | None]]]:
    names = [f"ep{i:02d}.mkv" for i in range(len(corpus.files))]
    got, _ = pl.compute_refined_keep_ranges(segments, corpus.prepared(), names, corpus.durations, cfg)
    return {i: got.get(name) for i, name in enumerate(names)}


def mmss(seconds: float) -> str:
    return pl._secs_to_mmss(seconds)


# ===========================================================================
# Edge material beside the intro: the studio logos
# ===========================================================================

def _logo_corpus(seed=1, n=6, logo_seconds=16.0, shared_by=None):
    """[logos][intro song][episode][ending song]; the logos recur in the
    first `shared_by` files (all by default), the others have their own."""
    c = Corpus(seed)
    logo, song, ending = c.material(logo_seconds), c.material(60), c.material(40)
    shared_by = n if shared_by is None else shared_by
    for i in range(n):
        c.file(("logo", logo if i < shared_by else logo_seconds), ("song", song), ("body", 200 + 3 * i),
               ("ending", ending))
    segments = [matched(c, "song", range(n)), matched(c, "ending", range(n))]
    return c, segments


def test_logos_before_the_intro_that_other_episodes_share_are_skipped_with_it():
    c, segments = _logo_corpus()
    got = keep(c, segments)
    for f in range(6):
        assert got[f] == [(mmss(c.span(f, "song")[1]), mmss(c.span(f, "ending")[0]))]
    # The original kept them: the ATSS "[0:00-0:16]" keep.
    assert keep(c, segments, OFF)[0][0] == (None, "00:16")


def test_a_cold_open_no_other_episode_carries_is_kept():
    c, segments = _logo_corpus(shared_by=0)
    got = keep(c, segments)
    assert got[0][0] == (None, "00:16")


def test_edge_material_must_recur_in_two_other_episodes():
    # Shared by two files: each finds it in only one other.
    c, segments = _logo_corpus(shared_by=2)
    got = keep(c, segments)
    assert got[0][0] == (None, "00:16") and got[1][0] == (None, "00:16")


def test_a_two_episode_folder_skips_no_gap():
    # One other episode carrying the logos is not evidence enough: it could
    # as well be the next episode recapping this one's cold open.
    c, segments = _logo_corpus(n=2)
    assert keep(c, segments)[0][0] == (None, "00:16")
    assert keep(c, segments, RangesConfig(match=CFG.match, edges=EdgeConfig(min_other_files=1)))[0][0] != \
        (None, "00:16")


def test_a_gap_mostly_unrecurring_is_kept_whole():
    # 16 s of shared logos, then a 34 s cold open of the episode's own.
    c = Corpus(2)
    logo, song, ending = c.material(16), c.material(60), c.material(40)
    for i in range(5):
        c.file(("logo", logo), ("cold open", 34), ("song", song), ("body", 200), ("ending", ending))
    got = keep(c, [matched(c, "song", range(5)), matched(c, "ending", range(5))])
    assert got[0][0] == (None, "00:50")


def test_gaps_longer_than_max_gap_sec_are_never_tested():
    c, segments = _logo_corpus(logo_seconds=40.0)
    assert keep(c, segments, RangesConfig(match=CFG.match, edges=EdgeConfig(max_gap_sec=30.0)))[0][0] == \
        (None, "00:40")
    assert keep(c, segments)[0][0] != (None, "00:40")


def test_recurrence_is_looked_for_on_the_same_side_only():
    # The "logos" of file 0 recur in the other files -- but in the middle of
    # their episodes, as a flashback would. That is not edge material.
    c = Corpus(3)
    clip, song, ending = c.material(16), c.material(60), c.material(40)
    c.file(("clip", clip), ("song", song), ("body", 300), ("ending", ending))
    for _ in range(4):
        c.file(("logo", 16), ("song", song), ("body a", 150), ("clip", clip), ("body b", 150), ("ending", ending))
    got = keep(c, [matched(c, "song", range(5)), matched(c, "ending", range(5))])
    assert got[0][0] == (None, "00:16")


# ===========================================================================
# Edge material after the outro: ads, promos
# ===========================================================================

def test_an_ad_after_the_ending_that_other_episodes_share_is_skipped():
    c = Corpus(4)
    song, ending, ad = c.material(60), c.material(40), c.material(15)
    for i in range(5):
        c.file(("song", song), ("body", 200 + i), ("ending", ending), ("ad", ad))
    segments = [matched(c, "song", range(5)), matched(c, "ending", range(5))]
    got = keep(c, segments)
    for f in range(5):
        assert got[f] == [(mmss(60), mmss(c.span(f, "ending")[0]))]
    assert keep(c, segments, OFF)[0][-1] == (mmss(c.span(0, "ad")[0]), None)


def test_a_promo_between_the_sting_and_the_ending_song_joins_the_outro():
    # [episode][sting][promo][ending song]: discovery matched the sting and
    # the song; the promo differs between groups of episodes, so it is a gap.
    c = Corpus(5)
    song, sting, ending = c.material(60), c.material(15), c.material(40)
    promos = [c.material(25), c.material(25)]
    for i in range(8):
        c.file(("song", song), ("body", 200 + i), ("sting", sting), ("promo", promos[i % 2]), ("ending", ending))
    segments = [matched(c, "song", range(8)), matched(c, "sting", range(8)), matched(c, "ending", range(8))]
    got = keep(c, segments)
    for f in range(8):
        assert got[f] == [(mmss(60), mmss(c.span(f, "sting")[0]))]
    assert len(keep(c, segments, OFF)[0]) == 2   # the original kept the promo


# ===========================================================================
# Repeats joined to neither edge
# ===========================================================================

def _flashback_corpus(seed=6, n=8):
    """File 1 shows a 45 s scene of file 0 again, in the middle of its episode."""
    c = Corpus(seed)
    song, ending, scene = c.material(60), c.material(40), c.material(45)
    c.file(("song", song), ("body a", 120), ("scene", scene), ("body b", 200), ("ending", ending))
    c.file(("song", song), ("body a", 220), ("scene", scene), ("body b", 100), ("ending", ending))
    for i in range(2, n):
        c.file(("song", song), ("body", 360 + i), ("ending", ending))
    segments = [matched(c, "song", range(n)), matched(c, "ending", range(n)), matched(c, "scene", [0, 1])]
    return c, segments


def test_a_flashback_matched_in_two_episodes_is_kept_in_both():
    c, segments = _flashback_corpus()
    got = keep(c, segments)
    for f in (0, 1):
        assert got[f] == [(mmss(60), mmss(c.span(f, "ending")[0]))]
    assert len(keep(c, segments, OFF)[0]) == 2   # the original skipped the scene


def test_a_repeat_most_episodes_carry_is_still_skipped_mid_episode():
    c = Corpus(7)
    song, ending, bumper = c.material(60), c.material(40), c.material(35)
    for i in range(8):
        c.file(("song", song), ("body a", 150 + i), ("bumper", bumper), ("body b", 150), ("ending", ending))
    got = keep(c, [matched(c, name, range(8)) for name in ("song", "bumper", "ending")])
    assert got[0] == [(mmss(60), mmss(c.span(0, "bumper")[0])),
                      (mmss(c.span(0, "bumper")[1]), mmss(c.span(0, "ending")[0]))]


def test_in_a_small_folder_a_standalone_repeat_must_recur_in_every_other_episode():
    c = Corpus(8)
    song, ending, bumper = c.material(60), c.material(40), c.material(35)
    for i in range(3):
        c.file(("song", song), ("body a", 150 + i), ("bumper", bumper), ("body b", 150), ("ending", ending))
    c.file(("song", song), ("body", 340), ("ending", ending))
    segments = [matched(c, "song", range(4)), matched(c, "ending", range(4)), matched(c, "bumper", range(3))]
    got = keep(c, segments)
    # Three other episodes, two carry the bumper: not enough to tell it from a flashback.
    assert got[0] == [(mmss(60), mmss(c.span(0, "ending")[0]))]


def test_an_intro_after_a_cold_open_is_skipped_in_a_small_folder():
    c = Corpus(15)
    song, ending = c.material(60), c.material(40)
    for i in range(3):
        c.file(("cold open", 40 + 5 * i), ("song", song), ("body", 250), ("ending", ending))
    got = keep(c, [matched(c, "song", range(3)), matched(c, "ending", range(3))])
    for f in range(3):
        start, end = c.span(f, "song")
        assert got[f] == [(None, mmss(start)), (mmss(end), mmss(c.span(f, "ending")[0]))]


def test_runs_joined_to_an_edge_are_skipped_however_few_files_share_them():
    # A recap right after the intro, matched only against the episode it recaps.
    c = Corpus(9)
    song, ending, recap = c.material(60), c.material(40), c.material(50)
    c.file(("song", song), ("body a", 100), ("recap", recap), ("body b", 200), ("ending", ending))
    c.file(("song", song), ("recap", recap), ("body", 300), ("ending", ending))
    for i in range(2, 6):
        c.file(("song", song), ("body", 350 + i), ("ending", ending))
    got = keep(c, [matched(c, "song", range(6)), matched(c, "ending", range(6)), matched(c, "recap", [0, 1])])
    assert got[1] == [(mmss(110), mmss(c.span(1, "ending")[0]))]   # recap skipped with the intro
    assert got[0] == [(mmss(60), mmss(c.span(0, "ending")[0]))]    # the scene it recaps is kept


# ===========================================================================
# The original rule, evidence, cancellation
# ===========================================================================

@pytest.mark.parametrize("seed", [11, 12, 13])
def test_disabled_gives_exactly_the_original_keep_ranges(seed):
    rng = np.random.default_rng(seed)
    names = [f"f{i}" for i in range(5)]
    durations = [float(rng.choice([0.0, 300.0, 600.0])) for _ in names]
    segments = []
    for _ in range(4):
        spans = []
        for f in range(5):
            if rng.random() < 0.7:
                a = float(rng.integers(0, 550))
                spans.append((f, a, a + float(rng.integers(-5, 80))))
        if len(spans) >= 2:
            segments.append(segment(*spans))
    prepared = pl.prepare_fingerprints([np.empty((0, 2), dtype=np.int64)] * 5, OFF)
    for merge in (False, True):
        cfg = RangesConfig(match=CFG.match, edges=EdgeConfig(enabled=False), merge_repeating_silences=merge)
        got, plan = pl.compute_refined_keep_ranges(segments, prepared, names, durations, cfg)
        assert list(got.items()) == list(pl.compute_keep_ranges(segments, names, durations, merge).items())
        assert plan.fills == () and plan.kept_repeats == {}


def test_skipped_edge_material_is_evidence_named_intro_or_outro():
    c = Corpus(10)
    logo, song, ending, ad = c.material(16), c.material(60), c.material(40), c.material(15)
    for i in range(4):
        c.file(("logo", logo), ("song", song), ("body", 200 + i), ("ending", ending), ("ad", ad))
    segments = [matched(c, "song", range(4)), matched(c, "ending", range(4))]
    names = [f"ep{i}.mkv" for i in range(4)]
    _, plan = pl.compute_refined_keep_ranges(segments, c.prepared(), names, c.durations, CFG)
    blocks = pl.compute_blocks(segments, names, c.durations, plan.fills)
    first = blocks["ep0.mkv"]
    assert [(b.kind, round(b.start_sec), round(b.end_sec)) for b in first] == \
        [("intro", 0, 16), ("intro", 16, 76), ("outro", 276, 316), ("outro", 316, 331)]
    logo_block = first[0]
    assert logo_block.matched_files == 4 and 0.5 <= logo_block.score <= 1.0


def test_the_refinement_checks_for_cancellation():
    c, segments = _logo_corpus()
    calls = []

    def check():
        calls.append(1)
        raise pl.AnalysisCancelled()

    with pytest.raises(pl.AnalysisCancelled):
        edges.plan_skips(segments, c.prepared().hashes, c.prepared().times, c.durations, CFG,
                         min_gap=pl.MIN_GAP_SEC, check=check)
    assert calls == [1]
    with pytest.raises(pl.AnalysisCancelled):
        pl.compute_refined_keep_ranges(segments, c.prepared(), [f"{i}" for i in range(6)], c.durations, CFG,
                                       cancel=lambda: True)


# ===========================================================================
# Silences beside a skip: the intro, the outro (merge_repeating_silences)
# ===========================================================================

HASH = CFG.hash
QUIET = RangesConfig(match=CFG.match, merge_repeating_silences=True)


class QuietCorpus(Corpus):
    """A Corpus whose pairs are real ones: (hash, t) stands for a peak at t
    and its partner at t + dt, dt in the hash's low bits and inside the same
    part -- what edges.peak_frames reads. A silence part has no peak."""

    def material(self, seconds: float, density: int = 20) -> tuple[np.ndarray, np.ndarray, float]:
        n = int(seconds * density)
        last = int(seconds * FPS) - 1
        frames = np.sort(self.rng.integers(0, last + 1, n))
        dt = np.minimum(self.rng.integers(HASH.dt_min, HASH.dt_max + 1, n), last - frames)
        hashes = (self.rng.integers(self._base, self._base + 10**8, n) << HASH.dt_bits) | dt
        self._base += 10**8
        return hashes, frames, seconds

    @staticmethod
    def silence(seconds: float) -> tuple[np.ndarray, np.ndarray, float]:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64), float(seconds)


def _quiet_corpus(*parts_of, n=5, seed=20):
    """Each file is [song][...parts][ending]; parts are (name, seconds) --
    that plus the file's index, its own --, (name, "silence"), (name,
    "unique", seconds) or (name, "shared", seconds) for one material every
    file carries."""
    c = QuietCorpus(seed)
    song, ending = c.material(60), c.material(40)
    shared = {}
    for i in range(n):
        parts = [("song", song)]
        for part in parts_of:
            name, kind = part[0], part[1]
            if kind == "silence":
                parts.append((name, c.silence(8)))
            elif kind == "shared":
                parts.append((name, shared.setdefault(name, c.material(part[2]))))
            elif kind == "unique":
                parts.append((name, c.material(part[2])))
            else:
                parts.append((name, kind + i))
        parts.append(("ending", ending))
        c.file(*parts)
    return c, [matched(c, "song", range(n)), matched(c, "ending", range(n))]


def test_the_silence_after_the_intro_is_skipped_with_it():
    c, segments = _quiet_corpus(("silence", "silence"), ("body", 200))
    on, off = keep(c, segments, QUIET), keep(c, segments)
    for f in range(5):
        silence_end = c.span(f, "silence")[1]
        (start, end), = on[f]
        # Up to a second short of the sound, rounded down to the second.
        assert silence_end - 2 <= _secs(start) <= silence_end - 1
        assert end == off[f][0][1]
        assert off[f][0][0] == mmss(60)


def test_the_song_tail_discovery_stopped_short_of_is_skipped_with_the_silence_after_it():
    # [song][the song's last 6 s, unmatched][silence][episode]: what ATSS 185
    # does at 2:55-3:11.
    c, segments = _quiet_corpus(("tail", "shared", 6), ("silence", "silence"), ("body", 200))
    names = [f"ep{i:02d}.mkv" for i in range(5)]
    got, plan = pl.compute_refined_keep_ranges(segments, c.prepared(), names, c.durations, QUIET)
    for f, name in enumerate(names):
        silence_end = c.span(f, "silence")[1]
        assert silence_end - 2 <= _secs(got[name][0][0]) <= silence_end - 1
        assert keep(c, segments)[f][0][0] == mmss(60)
    tails = [fill for fill in plan.fills if fill.side == edges.HEAD]
    assert len(tails) == 5 and all(fill.files == 5 and fill.coverage >= 0.5 for fill in tails)
    assert sorted(plan.silences) == list(range(5))


def test_dialogue_between_the_intro_and_a_silence_is_kept():
    c, segments = _quiet_corpus(("line", 6), ("silence", "silence"), ("body", 200))
    assert keep(c, segments, QUIET) == keep(c, segments)


@pytest.mark.parametrize("seconds,joined", [(1.5, True), (3.0, False)])
def test_a_fade_out_no_longer_than_the_slack_joins_untested(seconds, joined):
    # Nothing in the other episodes carries it: only its length decides.
    c, segments = _quiet_corpus(("fade", "unique", seconds), ("silence", "silence"), ("body", 200))
    on = keep(c, segments, QUIET)
    for f in range(5):
        silence_end = c.span(f, "silence")[1]
        assert (silence_end - 2 <= _secs(on[f][0][0]) <= silence_end - 1) is joined


def test_the_silence_before_the_outro_is_skipped_with_it():
    c, segments = _quiet_corpus(("body", 200), ("silence", "silence"))
    on, off = keep(c, segments, QUIET), keep(c, segments)
    for f in range(5):
        silence_start = c.span(f, "silence")[0]
        (start, end), = on[f]
        assert start == off[f][0][0]
        assert silence_start + 1 <= _secs(end) <= silence_start + 2
        assert _secs(off[f][0][1]) >= c.span(f, "ending")[0] - 1


def test_the_silences_beside_an_intro_after_a_cold_open_are_skipped_with_it():
    # The intro is a repeat skipped on its own, not a chain off the file's start.
    c = QuietCorpus(22)
    song, ending = c.material(60), c.material(40)
    for i in range(3):
        c.file(("cold open", 40 + 5 * i), ("before", c.silence(6)), ("song", song), ("after", c.silence(8)),
               ("body", 250), ("ending", ending))
    segments = [matched(c, "song", range(3)), matched(c, "ending", range(3))]
    on, off = keep(c, segments, QUIET), keep(c, segments)
    for f in range(3):
        before, after = c.span(f, "before"), c.span(f, "after")
        assert off[f][0] == (None, mmss(c.span(f, "song")[0]))
        (_, cold_open_end), (start, end) = on[f]
        assert before[0] + 1 <= _secs(cold_open_end) <= before[0] + 2
        assert after[1] - 2 <= _secs(start) <= after[1] - 1
        assert end == off[f][1][1]


def test_a_silence_between_two_skips_is_taken_once():
    # [song][silence][bumper every episode carries][episode][ending]
    c, segments = _quiet_corpus(("silence", "silence"), ("bumper", "shared", 35), ("body", 200))
    segments.append(matched(c, "bumper", range(5)))
    names = [f"ep{i:02d}.mkv" for i in range(5)]
    got, plan = pl.compute_refined_keep_ranges(segments, c.prepared(), names, c.durations, QUIET)
    for f, name in enumerate(names):
        assert len(plan.silences[f]) == 1
        assert got[name] == [(mmss(c.span(f, "bumper")[1]), mmss(c.span(f, "ending")[0]))]


def test_a_silence_in_the_middle_of_an_episode_is_kept():
    c, segments = _quiet_corpus(("body a", 100), ("silence", "silence"), ("body b", 100))
    assert keep(c, segments, QUIET) == keep(c, segments)


def test_silences_are_skipped_only_with_the_setting_on():
    c, segments = _quiet_corpus(("silence", "silence"), ("body", 200))
    assert keep(c, segments) != keep(c, segments, QUIET)
    names = [f"ep{i:02d}.mkv" for i in range(5)]
    _, plan = pl.compute_refined_keep_ranges(segments, c.prepared(), names, c.durations, CFG)
    assert plan.silences == {}


def test_silences_are_the_stretches_without_a_fingerprint_peak():
    rng = np.random.default_rng(21)
    step = int(0.2 * FPS)
    times = np.r_[np.arange(0, int(30 * FPS), step),
                  int(35 * FPS),                                   # a lone click: no partner within dt_max
                  np.arange(int(40 * FPS), int(50 * FPS), step),
                  np.arange(int(52 * FPS), int(60 * FPS), step)]    # a 2 s pause is not a silence
    fingerprint = fp.pair_peaks(rng.integers(0, 512, times.size), times, HASH)
    peaks = edges.peak_frames(fingerprint, QUIET)
    assert int(35 * FPS) not in peaks.tolist()
    got = edges.silences(peaks, 70.0, QUIET)
    assert [(round(a), round(b)) for a, b in got] == [(30, 40), (60, 70)]
    assert edges.silences(np.empty(0, dtype=np.int64), 70.0, QUIET) == [(0.0, 70.0)]


# ===========================================================================
# End to end through discovery: the ATSS root cause
# ===========================================================================

def test_logo_variants_too_short_for_discovery_are_skipped_end_to_end():
    """Two groups of episodes open with different studio logos (18 s, 16 s)
    before the same intro song, so the logo sits at a different offset from
    the song in each group and neither logo reaches min_length_sec (30 s).
    Discovery matches logo + song in one group and only the song in the
    other -- the second group kept its logos as [0:00-0:16]."""
    c = Corpus(14)
    logo_a, logo_b, song, ending = c.material(18), c.material(16), c.material(90), c.material(60)
    for i in range(10):
        logo = logo_a if i < 5 else logo_b
        c.file(("logo", logo), ("song", song), ("body", 300 + 7 * i), ("ending", ending))
    names = [f"ep{i:02d}.mkv" for i in range(10)]
    prepared = c.prepared()
    segments = pl.discover_segments(c.files, c.durations, CFG, prepared=prepared)

    original = pl.compute_keep_ranges(segments, names, c.durations)
    # The bug, reproduced: one group keeps its logos as a leading keep.
    assert any(ranges[0][0] is None and 15 <= _secs(ranges[0][1]) <= 18 for ranges in original.values())

    got, plan = pl.compute_refined_keep_ranges(segments, prepared, names, c.durations, CFG)
    for i, name in enumerate(names):
        song_end = c.span(i, "song")[1]
        ending_start = c.span(i, "ending")[0]
        (start, end), = got[name]      # one keep: the episode, logos skipped with the intro
        # Discovery pads a match by up to dt_max (3 s) past its last hash.
        assert abs(_secs(start) - song_end) <= 3.5 and abs(_secs(end) - ending_start) <= 3.5
    assert plan.fills


def _secs(text: str) -> float:
    minutes, seconds = text.split(":")
    return int(minutes) * 60 + int(seconds)
