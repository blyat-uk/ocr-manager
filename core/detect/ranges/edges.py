"""From matched segments to the spans a run skips.

Discovery (pipeline.discover_segments) finds audio that repeats across the
folder in runs of at least ``MatchConfig.min_length_sec`` (30 s in the app)
at one offset per file. The original turned every match straight into a
skip and everything between matches into a keep. Two kinds of material
defeat that rule:

* Edge material shorter than min_length_sec, or placed differently against
  the intro from one group of episodes to the next: studio logos and a
  licence card before the opening song, an ad or a promo after the ending
  song. Discovery matches the song; the 15-25 s beside it never becomes a
  segment of its own, so it was kept -- a ``[0:00-0:16]`` keep before every
  intro, a 15 s keep after every outro. Lowering min_length_sec everywhere
  finds it, but also matches short reused music in the middle of episodes
  and skips dialogue there.
* Reused footage. A flashback matches the scene it repeats, in its own
  episode and in the one it came from, and both were skipped -- dialogue
  lost twice.

So each file's merged matches (``Run``) are split by the longest stretch no
run covers -- the episode itself, its "body" -- into a head side and a tail
side. From each end of the file a chain grows inward, run by run, across
gaps that are too short to keep (``min_gap``) or are edge material: at most
``EdgeConfig.max_gap_sec`` long, with at least ``min_coverage`` of it
recurring, in pieces of at least ``min_run_sec`` at one offset, in
``min_other_files`` other episodes. A chain is skipped whole, from the file's
edge to its innermost run.

A run joined to neither chain is skipped only when ``min_coverage`` of it
recurs in ``repeat_min_files`` other episodes: an end-of-episode sting does,
a flashback recurs in the one or two episodes that show the same scene.

Recurrence is only looked for on the same side of the other episodes:
before their body for the head side, after it for the tail side, each
reaching max_gap_sec into the body, where whatever discovery missed in that
episode too would sit. A recap or a flashback that echoes the middle of
another episode does not count.

With merge_repeating_silences (the "Merge repeating silences" setting), a
silence beside a skip is skipped with it: nobody speaks in it, so it holds
no dialogue -- only labels, hence a setting. A silence is a stretch with no
fingerprint peak (``silences``): peaks are kept above an absolute noise
floor, a few in every second of sound, so even quiet room tone has them and
digital silence has none. Each skip -- either chain, a repeat skipped on its
own (an intro after a cold open), and the file's start and end as empty
ones -- grows over the next silence on each side when the audio between them
is no longer than ``EdgeConfig.silence_slack_sec`` or is edge material by
the test above (the last seconds of an intro song discovery stopped short
of, before the silence that follows it), then on to the next silence the
same way, never over a run it does not hold. It stops ``silence_guard_sec``
short of the peak on the far side, rounded to the whole second towards the
silence: a second keeps only its loudest peaks, so sound can start up to a
second before its first one, or end up to a second after its last.

Nothing here touches discovery: the same segments come out, and
``EdgeConfig.enabled=False`` restores the original skips
(pipeline.compute_keep_ranges).
"""
from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

import numpy as np

from core.detect.ranges.config import RangesConfig

HEAD = "head"
TAIL = "tail"


@dataclass(frozen=True)
class Run:
    """Overlapping matches of one file merged, in seconds. ``files`` is the
    most files any segment behind it was matched in, this one included."""
    start: float
    end: float
    files: int


@dataclass(frozen=True)
class EdgeFill:
    """A gap skipped as edge material: ``files`` episodes carry some of it
    (this one included), ``coverage`` of it recurs in enough of them."""
    file: int
    side: str           # HEAD | TAIL
    start: float
    end: float
    files: int
    coverage: float


@dataclass(frozen=True)
class SkipPlan:
    skips: dict[int, list[tuple[float, float]]]   # file -> sorted, disjoint (start, end) seconds
    fills: tuple[EdgeFill, ...]
    kept_repeats: dict[int, list[Run]]            # runs matched but left in as content
    silences: dict[int, list[tuple[float, float]]] = field(default_factory=dict)   # skipped with a skip beside them


def peak_frames(fingerprint: np.ndarray, cfg: RangesConfig) -> np.ndarray:
    """Sorted frames of the spectral peaks a file's raw fingerprint (before
    stop-word removal) pairs: a (hash, t) pair stands for a peak at t and
    its partner at t + dt, dt the hash's low ``dt_bits``. A peak in no pair
    -- nothing else within dt_max of it, a click in a silence -- is not
    there."""
    pairs = np.asarray(fingerprint, dtype=np.int64).reshape(-1, 2)
    t = pairs[:, 1]
    dt = pairs[:, 0] & ((1 << cfg.hash.dt_bits) - 1)
    return np.unique(np.concatenate([t, t + dt]))


def silences(peaks: np.ndarray, duration: float, cfg: RangesConfig) -> list[tuple[float, float]]:
    """(start, end) seconds of every stretch of at least ``silence_min_sec``
    between consecutive ``peaks`` (peak_frames), and before the first and
    after the last, up to ``duration``: from a peak (or the file's start)
    to the next peak (or the file's end)."""
    fps = cfg.dsp.frames_per_sec
    bounds = np.r_[0.0, np.asarray(peaks, dtype=np.float64) / fps, max(duration, 0.0)]
    starts, ends = bounds[:-1], bounds[1:]
    long_enough = ends - starts >= cfg.edges.silence_min_sec
    return [(float(a), float(b)) for a, b in zip(starts[long_enough], ends[long_enough])]


def file_runs(segments: Sequence, n_files: int) -> dict[int, list[Run]]:
    """Each file's matches, sorted and merged where they touch or overlap
    (the original's merge rule: a match starting at or before the previous
    end extends it)."""
    per_file: dict[int, list[tuple[float, float, int]]] = {}
    for seg in segments:
        files = len({m.file for m in seg.matches})
        for m in seg.matches:
            if 0 <= m.file < n_files:
                per_file.setdefault(m.file, []).append((m.start_sec, m.end_sec, files))
    runs: dict[int, list[Run]] = {}
    for f, items in per_file.items():
        items.sort(key=lambda item: item[0])
        merged: list[list] = []
        for start, end, files in items:
            if merged and start <= merged[-1][1]:
                merged[-1][1] = max(merged[-1][1], end)
                merged[-1][2] = max(merged[-1][2], files)
            else:
                merged.append([start, end, files])
        runs[f] = [Run(float(s), float(e), int(k)) for s, e, k in merged]
    return runs


def gaps_of(runs: Sequence[Run], duration: float) -> list[tuple[float, float]]:
    """The stretches no run covers: before run 0, between runs, after the
    last (that one ends at the duration, or where the last run ends if it
    runs past it). ``len(runs) + 1`` entries; some may be empty."""
    gaps = []
    cursor = 0.0
    for run in runs:
        gaps.append((cursor, max(cursor, run.start)))
        cursor = max(cursor, run.end)
    gaps.append((cursor, max(cursor, duration)))
    return gaps


def body_index(gaps: Sequence[tuple[float, float]]) -> int:
    """Index of the longest gap -- the episode itself; the earliest of equals."""
    lengths = [end - start for start, end in gaps]
    return int(np.argmax(lengths))


class _SideIndex:
    """Every file's fingerprints on one side (head or tail), sorted by hash,
    for "does this audio recur on the same side of other files?" queries."""

    def __init__(self, file_h: Sequence[np.ndarray], file_t: Sequence[np.ndarray],
                 zones: dict[int, tuple[int, int]]):
        hashes, times, files = [], [], []
        for f, (lo, hi) in zones.items():
            t = file_t[f]
            keep = (t >= lo) & (t <= hi)
            hashes.append(file_h[f][keep])
            times.append(t[keep])
            files.append(np.full(int(np.count_nonzero(keep)), f, dtype=np.int64))
        if hashes:
            h = np.concatenate(hashes)
            order = np.argsort(h, kind="stable")
            self.hashes = h[order]
            self.times = np.concatenate(times)[order]
            self.files = np.concatenate(files)[order]
        else:
            self.hashes = self.times = self.files = np.empty(0, dtype=np.int64)
        self.max_time = int(self.times.max()) if self.times.size else 0

    def recurrence(self, f: int, q_h: np.ndarray, q_t: np.ndarray, lo: int, hi: int, *,
                   min_count: int, tolerance: int, gap_frames: int, min_run: int,
                   pad_before: int, pad_after: int) -> tuple[np.ndarray, set[int]]:
        """(per frame of [lo, hi]: how many other files carry that frame's
        audio, the set of those files).

        A file carries a frame when one of its runs covers it: query hashes
        at one offset into that file (within ``tolerance`` frames of a local
        histogram peak of at least ``min_count`` hashes), no more than
        ``gap_frames`` apart, spanning at least ``min_run`` frames -- the
        same tests discovery applies, on a smaller scale. A run is padded
        like discovery's (``pad_before``/``pad_after``), because a hash
        anchored at t stands for audio up to its partner peak."""
        counts = np.zeros(max(hi - lo + 1, 0), dtype=np.int64)
        if counts.size == 0 or q_h.size == 0 or self.hashes.size == 0:
            return counts, set()
        start = np.searchsorted(self.hashes, q_h, side="left")
        stop = np.searchsorted(self.hashes, q_h, side="right")
        n = stop - start
        total = int(n.sum())
        if total == 0:
            return counts, set()
        first = np.cumsum(n) - n
        ref = np.repeat(start - first, n) + np.arange(total)
        other = self.files[ref]
        t_q = np.repeat(q_t, n)
        mine = other != f
        other, t_q, t_ref = other[mine], t_q[mine], self.times[ref][mine]
        if other.size == 0:
            return counts, set()

        # One key per (other file, offset); keys of different files never
        # come within `tolerance` of each other.
        offset = max(self.max_time, int(q_t.max())) + tolerance + 1
        span = 2 * offset + 2 * tolerance + 1
        keys = other * span + (t_ref - t_q + offset)
        order = np.argsort(keys, kind="stable")
        keys, t_q = keys[order], t_q[order]
        uniq, counts_per_key = np.unique(keys, return_counts=True)
        cum = np.r_[0, np.cumsum(counts_per_key)]
        window = (cum[np.searchsorted(uniq, uniq + tolerance, side="right")]
                  - cum[np.searchsorted(uniq, uniq - tolerance, side="left")])
        window_max = window.copy()
        for shift in range(1, min(tolerance, uniq.size - 1) + 1):   # keys within tolerance are <= tolerance apart
            right_ok = np.r_[uniq[shift:] - uniq[:-shift] <= tolerance, np.zeros(shift, dtype=bool)]
            right = np.r_[window[shift:], np.zeros(shift, dtype=window.dtype)]
            window_max = np.maximum(window_max, np.where(right_ok, right, 0))
            left_ok = np.r_[np.zeros(shift, dtype=bool), uniq[shift:] - uniq[:-shift] <= tolerance]
            left = np.r_[np.zeros(shift, dtype=window.dtype), window[:-shift]]
            window_max = np.maximum(window_max, np.where(left_ok, left, 0))
        peaks = uniq[(window >= min_count) & (window == window_max)]
        if peaks.size == 0:
            return counts, set()

        # Each pair joins the first peak within tolerance of its key.
        j = np.searchsorted(peaks, keys - tolerance, side="left")
        j_ok = j < peaks.size
        aligned = np.zeros(keys.size, dtype=bool)
        aligned[j_ok] = peaks[j[j_ok]] <= keys[j_ok] + tolerance
        if not aligned.any():
            return counts, set()
        peak_of = peaks[j[aligned]]
        frames = t_q[aligned]
        order = np.lexsort((frames, peak_of))
        peak_of, frames = peak_of[order], frames[order]
        breaks = np.flatnonzero((np.diff(peak_of) != 0) | (np.diff(frames) > gap_frames))
        starts = np.r_[0, breaks + 1]
        ends = np.r_[breaks, frames.size - 1]
        long_enough = frames[ends] - frames[starts] >= min_run
        if not long_enough.any():
            return counts, set()
        run_files = (peak_of[starts[long_enough]] // span).tolist()
        run_lo = (frames[starts[long_enough]] - pad_before).tolist()
        run_hi = (frames[ends[long_enough]] + pad_after).tolist()

        by_file: dict[int, list[tuple[int, int]]] = {}
        for g, a, b in zip(run_files, run_lo, run_hi):
            a, b = max(a, lo), min(b, hi)
            if a <= b:
                by_file.setdefault(int(g), []).append((a, b))
        diff = np.zeros(counts.size + 1, dtype=np.int64)
        for spans in by_file.values():
            spans.sort()
            cur_a, cur_b = spans[0]
            for a, b in spans[1:]:
                if a <= cur_b + 1:
                    cur_b = max(cur_b, b)
                else:
                    diff[cur_a - lo] += 1
                    diff[cur_b - lo + 1] -= 1
                    cur_a, cur_b = a, b
            diff[cur_a - lo] += 1
            diff[cur_b - lo + 1] -= 1
        return np.cumsum(diff)[:-1], set(by_file)


def plan_skips(
    segments: Sequence,
    file_h: Sequence[np.ndarray],
    file_t: Sequence[np.ndarray],
    durations: Sequence[float],
    cfg: RangesConfig,
    *,
    min_gap: float,
    check: Callable[[], None] | None = None,
    peaks: Sequence[np.ndarray] | None = None,
) -> SkipPlan:
    """Every file's skipped spans (see the module docstring), the gaps
    skipped as edge material, the matched runs left in as content and the
    silences skipped with an edge.

    ``file_h``/``file_t`` are each file's fingerprints after stop-word
    removal, as discovery used them. ``min_gap`` is the shortest keep worth
    having (pipeline.MIN_GAP_SEC): a shorter gap joins its neighbours
    without a test. ``check`` is called once per file and may raise to
    cancel. ``peaks`` (each file's peak_frames) is where the silences are;
    without it, or with ``cfg.merge_repeating_silences`` off, none is
    skipped."""
    n = len(durations)
    runs = file_runs(segments, n)
    ecfg = cfg.edges
    if not ecfg.enabled or n < 2:
        return SkipPlan({f: [(r.start, r.end) for r in rs] for f, rs in runs.items()}, (), {})

    fps = cfg.dsp.frames_per_sec
    gaps = {f: gaps_of(rs, durations[f] or 0.0) for f, rs in runs.items()}
    bodies = {f: body_index(g) for f, g in gaps.items()}
    # Where a file's edge material may be: before (after) its body, and up
    # to max_gap_sec into it -- what discovery missed in that file too sits
    # at the ends of its body.
    reach = ecfg.max_gap_sec
    zones = {
        HEAD: {f: (0, int(math.ceil(min(gaps[f][b][0] + reach, gaps[f][b][1]) * fps)))
               for f, b in bodies.items()},
        TAIL: {f: (int(max(gaps[f][b][1] - reach, gaps[f][b][0]) * fps),
                   int(math.ceil(max(durations[f] or 0.0, gaps[f][-1][1]) * fps)) + 1)
               for f, b in bodies.items()},
    }
    indexes: dict[str, _SideIndex] = {}
    others = n - 1
    # Edge material recurs in this many other files; one recurrence is no
    # evidence (the next episode may recap a cold open), so a folder with
    # fewer other files than this skips no gap at all.
    need = max(1, ecfg.min_other_files)
    # A standalone repeat must recur in this many other files -- in all of
    # them when the folder has fewer (an intro after a cold open in a
    # three-episode folder recurs in both others; a flashback rarely does).
    need_repeat = max(1, min(ecfg.repeat_min_files, others))
    query = dict(
        min_count=ecfg.min_count,
        tolerance=cfg.match.delta_tolerance,
        gap_frames=cfg.match.gap_frames,
        min_run=int(ecfg.min_run_sec * fps),
        pad_before=cfg.hash.dt_min,
        pad_after=cfg.hash.dt_max,
    )

    def recurring(f: int, side: str, spans: list[tuple[float, float]],
                  at_least: int) -> list[tuple[float, int]]:
        """For each span (seconds) of file f, in one query: the share of its
        frames whose audio recurs on `side` of at least `at_least` other
        files, and the most other files any of its frames recurs in."""
        if not spans:
            return []
        if side not in indexes:
            indexes[side] = _SideIndex(file_h, file_t, zones[side])
        frames = [(int(a * fps), int(math.ceil(b * fps))) for a, b in spans]
        lo = min(a for a, _ in frames)
        hi = max(b for _, b in frames)
        t = file_t[f]
        inside = np.zeros(t.size, dtype=bool)
        for a, b in frames:
            inside |= (t >= a) & (t <= b)
        recur, _ = indexes[side].recurrence(f, file_h[f][inside], t[inside], lo, hi, **query)
        out = []
        for a, b in frames:
            counts = recur[a - lo:b - lo + 1]
            if counts.size == 0:
                out.append((0.0, 0))
            else:
                out.append((float(np.count_nonzero(counts >= at_least)) / counts.size, int(counts.max())))
        return out

    def edge_material(f: int, side: str) -> dict[int, EdgeFill]:
        """The gaps on f's `side` of its body that may join a chain: short
        enough to test, long enough to keep, and recurring enough."""
        body = bodies[f]
        indices = range(0, body) if side == HEAD else range(body + 1, len(gaps[f]))
        wanted = [i for i in indices if min_gap <= gaps[f][i][1] - gaps[f][i][0] <= ecfg.max_gap_sec]
        found = {}
        for i, (coverage, most) in zip(wanted, recurring(f, side, [gaps[f][i] for i in wanted], need)):
            if coverage >= ecfg.min_coverage:
                found[i] = EdgeFill(f, side, gaps[f][i][0], gaps[f][i][1], most + 1, coverage)
        return found

    quiet = ({f: silences(peaks[f], durations[f] or 0.0, cfg) for f in runs}
             if cfg.merge_repeating_silences and peaks is not None else None)
    joined: dict[int, list[tuple[float, float]]] = {}

    def joins(f: int, side: str, start: float, end: float) -> EdgeFill | bool:
        """Whether the audio from `start` to `end`, between a skip and a
        silence, may be skipped with them: True when it is short enough,
        its EdgeFill when it is edge material, False otherwise."""
        if end - start <= ecfg.silence_slack_sec:
            return True
        if end - start > ecfg.max_gap_sec:
            return False
        (coverage, most), = recurring(f, side, [(start, end)], need)
        return EdgeFill(f, side, start, end, most + 1, coverage) if coverage >= ecfg.min_coverage else False

    def quiet_after(f: int, side: str, end: float, limit: float) -> tuple[float, float]:
        """Where a skip ending at `end` ends once it grows over the
        silences after it, up to `limit`, and where the last of them ends."""
        reached = taken = end
        for a, b in quiet[f]:
            if b <= reached:
                continue
            if a >= limit:
                break
            fill = joins(f, side, reached, a)
            if fill is False:
                break
            if isinstance(fill, EdgeFill):
                fills.append(fill)
            joined.setdefault(f, []).append((a, b))
            reached, taken = min(b, limit), b
            end = max(end, math.floor(reached - ecfg.silence_guard_sec))
        return end, taken

    def quiet_before(f: int, side: str, start: float, limit: float) -> float:
        """Where a skip starting at `start` starts once it grows back over
        the silences before it, down to `limit`."""
        reached = start
        for a, b in reversed(quiet[f]):
            if a >= reached:
                continue
            if b <= limit:
                break
            fill = joins(f, side, b, reached)
            if fill is False:
                break
            if isinstance(fill, EdgeFill):
                fills.append(fill)
            joined.setdefault(f, []).append((a, b))
            reached = max(a, limit)
            start = min(start, math.ceil(reached + ecfg.silence_guard_sec))
        return start

    def grown(f: int, spans: list[tuple[float, float]], rs: list[Run], body_start: float,
              file_end: float) -> list[tuple[float, float]]:
        """File f's skipped `spans`, each grown over the silences beside
        it -- the file's start and end too, as empty skips of their own --
        but never over a run it does not hold."""
        spans = sorted(spans)
        if not spans or spans[0][0] > 0.0:
            spans.insert(0, (0.0, 0.0))
        if spans[-1][1] < file_end:
            spans.append((file_end, file_end))
        out: list[tuple[float, float]] = []
        taken = 0.0                           # where the silences the previous skip took end
        for start, end in spans:
            low = max([r.end for r in rs if r.end <= start] + [taken])
            high = min([r.start for r in rs if r.start >= end] + [file_end])
            start = quiet_before(f, HEAD if start <= body_start else TAIL, start, low)
            end, taken = quiet_after(f, HEAD if end <= body_start else TAIL, end, high)
            if end > start:
                out.append((start, end))
        return out

    skips: dict[int, list[tuple[float, float]]] = {}
    fills: list[EdgeFill] = []
    kept: dict[int, list[Run]] = {}
    for f, rs in runs.items():
        if check is not None:
            check()
        duration = durations[f] or 0.0
        g = gaps[f]
        body = bodies[f]
        spans: list[tuple[float, float]] = []

        head = edge_material(f, HEAD)
        linked_head = 0                       # runs[:linked_head] hang off the file start
        while linked_head < body:             # runs[:body] lie before the body, runs[body:] after it
            i = linked_head                   # the gap before runs[linked_head]
            if g[i][1] - g[i][0] < min_gap:
                linked_head += 1
            elif i in head:
                fills.append(head[i])
                linked_head += 1
            else:
                break
        if linked_head:
            spans.append((0.0, rs[linked_head - 1].end))

        tail = edge_material(f, TAIL)
        linked_tail = len(rs)                 # runs[linked_tail:] hang off the file end
        while linked_tail > body:
            i = linked_tail                   # the gap after runs[linked_tail - 1]
            if g[i][1] - g[i][0] < min_gap:
                linked_tail -= 1
            elif i in tail:
                fills.append(tail[i])
                linked_tail -= 1
            else:
                break

        loose = list(range(linked_head, linked_tail))
        strength = {}
        for side, members in ((HEAD, [k for k in loose if k < body]), (TAIL, [k for k in loose if k >= body])):
            spans_of = [(rs[k].start, rs[k].end) for k in members]
            for k, (coverage, _) in zip(members, recurring(f, side, spans_of, need_repeat)):
                strength[k] = coverage
        for k in loose:
            if strength[k] >= ecfg.min_coverage:
                spans.append((rs[k].start, rs[k].end))
            else:
                kept.setdefault(f, []).append(rs[k])
        if linked_tail < len(rs):
            spans.append((rs[linked_tail].start, max(duration, rs[-1].end)))
        if quiet is not None:
            spans = grown(f, spans, rs, g[body][0], max(duration, rs[-1].end))
        if spans:
            skips[f] = sorted(spans)
    return SkipPlan(skips, tuple(fills), kept, {f: sorted(found) for f, found in joined.items()})
