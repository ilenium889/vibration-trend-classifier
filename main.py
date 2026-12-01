#!/usr/bin/env python3
"""Vibration trend classification and onset estimation.

Reads one JSON object per .in file from MAKEFUN_INPUT_DIR:
    {"timestamps": [...], "values": [...]}
and writes one JSON object per case to MAKEFUN_OUTPUT_DIR:
    {"label": <one of five labels>, "onset_time": <number or null>}

Labels: sustained_rise, step_stable, spike_recovery, no_change,
insufficient_data.

Method (original implementation, Python 3.13 standard library only):
  * Work in log10(value) space (vibration amplitudes are multiplicative).
  * Separate inactive "floor" readings from active readings by the largest
    gap in the sorted log-values whose low side is a minority of the
    readings (a gap isolating a few high outliers is not a floor);
    a low cluster that looks like a genuine pre-change level (contains
    the first reading, spans >= 10 days) is kept as active.
  * Rules A/B (insufficient data): fewer than 15 active readings, or an
    active span under 14 days, takes precedence over any shape.
  * A spike is a long run of readings above the 80th percentile of the
    active values that then recovers toward the earlier level.
  * A level shift is found with a Mann-Whitney rank split over all split
    points (O(n log n) via rank prefix sums); a shift needs |z| >= 4 and
    a median difference of >= 0.05 in log space.
  * A shift is confirmed only with >= 6 readings spanning >= 10 days
    before it and >= 7 readings spanning >= 14 days after it; otherwise
    rule C (a clear upward departure only at the very end, 2-5 elevated
    readings, tail under 7 days) decides between insufficient_data and
    no_change.
  * Shape: a spike that recovers is spike_recovery; a post-change level
    that keeps climbing is sustained_rise; otherwise step_stable.
  * Onset: the rank-split boundary for steps (the boundary between the
    last pre-change and first post-change reading), the spike run start
    for spikes, and for rises the first durable crossing of the
    pre-change level (baseline from the pre-split readings excluding
    the last 8, which are already elevated for a gradual rise).

Deterministic: no randomness, no time, no hashing of un-ordered data;
the same input always produces the same output bytes.
"""

import json
import math
import os
import statistics
import sys

# ---------------------------------------------------------------- helpers


def med(xs):
    return statistics.median(xs)


def mad(xs, centre=None):
    if not xs:
        return 0.0
    c = centre if centre is not None else med(xs)
    return med([abs(x - c) for x in xs])


def median_filter(y, w=3):
    """Odd-window median filter (edge values repeat)."""
    n = len(y)
    if n == 0:
        return []
    h = w // 2
    out = []
    for i in range(n):
        lo = max(0, i - h)
        hi = min(n, i + h + 1)
        out.append(med(y[lo:hi]))
    return out


def _corr(xs, ys):
    n = len(xs)
    if n < 3:
        return 0.0
    mx = sum(xs) / n
    my = sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    syy = sum((y - my) ** 2 for y in ys)
    if sxx <= 0 or syy <= 0:
        return 0.0
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    return sxy / math.sqrt(sxx * syy)


def linfit(xs, ys):
    """Least-squares line y = a + b*x; returns (a, b)."""
    n = len(xs)
    if n == 0:
        return 0.0, 0.0
    mx = sum(xs) / n
    my = sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    if sxx <= 0:
        return my, 0.0
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    b = sxy / sxx
    return my - b * mx, b


# ------------------------------------------------------- floor / active split


def floor_split(t, v):
    """Return a boolean mask of active readings.

    The low set is the values below the largest gap (>= 0.5 in log10)
    in the sorted log-values. If that low set looks like a genuine
    pre-change level (it contains the first reading, has >= 6 readings,
    and spans >= 10 days with a tight spread), all readings are active;
    otherwise the low set is an inactive floor and only the rest are.
    """
    n = len(t)
    if n == 0:
        return []
    y = [math.log10(x) if x > 0 else -12.0 for x in v]
    srt = sorted(y)
    # A floor boundary is a large gap (>= 0.5 in log10) whose low side is
    # a minority of the readings. A gap that isolates one or two high
    # outliers (low side ~ the whole series) is not a floor boundary:
    # it would wrongly discard the entire baseline. Take the largest
    # gap whose low side is under half the readings.
    gaps = []
    for i in range(n - 1):
        g = srt[i + 1] - srt[i]
        if g >= 0.5:
            gaps.append((g, i))
    gaps.sort(reverse=True)
    best_i = -1
    for g, i in gaps:
        if i + 1 < n / 2:
            best_i = i
            break
    if best_i < 0:
        return [True] * n
    thr = (srt[best_i] + srt[best_i + 1]) / 2.0
    low_idx = [i for i in range(n) if y[i] < thr]
    low_t = [t[i] for i in low_idx]
    low_y = [y[i] for i in low_idx]
    if (
        low_idx
        and low_idx[0] == 0
        and len(low_idx) >= 6
        and (low_t[-1] - low_t[0]) >= 10.0
        and (max(low_y) - min(low_y)) < 0.35
    ):
        return [True] * n
    return [y[i] >= thr for i in range(n)]


# ------------------------------------------------------------- rank split


def rank_split_z(y):
    """Mann-Whitney rank split. Returns (best |z|, best split index k).

    Splits y into y[:k] and y[k:]; k ranges over [6, n-7]. Uses average
    ranks and prefix sums, so the scan is O(n log n).
    """
    n = len(y)
    if n < 13:
        return 0.0, n // 2
    order = sorted(range(n), key=lambda i: y[i])
    rank = [0.0] * n
    i = 0
    while i < n:
        j = i
        while j + 1 < n and y[order[j + 1]] == y[order[i]]:
            j += 1
        avg = (i + j) / 2.0 + 1.0
        for k in range(i, j + 1):
            rank[order[k]] = avg
        i = j + 1
    pref = [0.0]
    for r in rank:
        pref.append(pref[-1] + r)
    best_z = 0.0
    best_k = 6
    for k in range(6, n - 6):
        if n - k < 7:
            break
        r1 = pref[k]
        u = r1 - k * (k + 1) / 2.0
        mu = k * (n - k) / 2.0
        sd = math.sqrt(k * (n - k) * (n + 1) / 12.0)
        if sd <= 0:
            continue
        z = abs(u - mu) / sd
        if z > best_z:
            best_z = z
            best_k = k
    return best_z, best_k


# ---------------------------------------------------------------- spike run


def spike_run(at, ay):
    """Longest run (allowing one single gap) of readings above the 80th
    percentile of the active log-values. Returns (start_idx, end_idx,
    run_median, pre_75th) or None if no run of >= 4 exists."""
    n = len(ay)
    if n < 8:
        return None
    srt = sorted(ay)
    p80 = srt[int(0.80 * (n - 1))]
    above = [v > p80 for v in ay]
    best = None
    i = 0
    while i < n:
        if not above[i]:
            i += 1
            continue
        j = i
        gap_used = False
        while j + 1 < n:
            if above[j + 1]:
                j += 1
            elif not gap_used and j + 2 < n and above[j + 2]:
                gap_used = True
                j += 2
            else:
                break
        if j - i + 1 >= 4:
            if best is None or (j - i + 1) > (best[1] - best[0] + 1):
                best = (i, j)
        i = j + 1
    if best is None:
        return None
    s, e = best
    pre = ay[:s] if s > 0 else ay
    pre75 = sorted(pre)[int(0.75 * (len(pre) - 1))]
    return (s, e, med(ay[s : e + 1]), pre75)


# ---------------------------------------------------------------- classifier


def classify(t, v):
    """Return (label, onset_time or None)."""
    n = len(t)
    if n < 4:
        return "insufficient_data", None
    # Keep (time, value) pairs sorted by time.
    pairs = sorted(zip(t, v))
    t = [p[0] for p in pairs]
    v = [p[1] for p in pairs]
    if n < 15:
        return "insufficient_data", None
    y = [math.log10(x) if x > 0 else -12.0 for x in v]
    mask = floor_split(t, v)
    act = [(tt, yy) for tt, yy, mk in zip(t, y, mask) if mk]
    if len(act) < 15:
        return "insufficient_data", None
    at = [a[0] for a in act]
    ay = [a[1] for a in act]
    if at[-1] - at[0] < 14.0:
        return "insufficient_data", None
    m = len(at)

    # --- spike run (checked before the level shift) ---
    run = spike_run(at, ay)
    run_ok = False
    run_start = None
    if run is not None:
        s, e, rmed, pre75 = run
        # A genuine spike rises above the earlier level and then returns
        # to it. The recovery is judged on the 75th percentile of the
        # readings after the run, not the median: in a two-level series
        # the median can sit in the low level and fake a recovery after
        # a step that stayed high.
        if rmed - pre75 > 0.10:
            after = ay[e + 1 :] if e + 1 < m else []
            if len(after) >= 2:
                after75 = sorted(after)[int(0.75 * (len(after) - 1))]
                if after75 - pre75 < 0.3 * (rmed - pre75):
                    run_ok = True
                    run_start = s

    # --- level shift (rank split) ---
    z, k = rank_split_z(ay)
    shift = None
    if z >= 4.0:
        diff = med(ay[k:]) - med(ay[:k])
        if abs(diff) >= 0.05:
            shift = (k, diff)
    if shift is None:
        # A gradual rise may not separate cleanly enough for the rank
        # split (|z| < 4). Accept a weaker split when a linear trend
        # over the whole series is itself strongly significant.
        a_tr, b_tr = linfit(at, ay)
        if b_tr > 0:
            r = _corr(at, ay)
            if abs(r) < 0.999 and m > 4:
                t_stat = r * math.sqrt((m - 2) / max(1e-12, 1 - r * r))
                if t_stat > 4.0 and z >= 2.5:
                    diff = med(ay[k:]) - med(ay[:k])
                    if abs(diff) >= 0.05:
                        shift = (k, diff)

    # --- no spike, no shift: rule C or no change ---
    if not run_ok and shift is None:
        return _tail_or_no_change(at, ay)

    # --- spike without a shift (or with a shift that fails confirmation) ---
    if run_ok and shift is None:
        if _confirm(at, run_start):
            return "spike_recovery", _mid(at, run_start)
        return _tail_or_no_change(at, ay)

    # --- shift present ---
    k, diff = shift
    if diff < 0:
        # A downward shift is not a change label.
        return _tail_or_no_change(at, ay)
    if not _confirm(at, k):
        return _tail_or_no_change(at, ay)
    # If a spike run starts near the shift and recovers, it is a spike.
    if run_ok and run_start is not None and abs(run_start - k) <= 5:
        return "spike_recovery", _mid(at, run_start)
    # Shape from post-change thirds (by time).
    pre = ay[:k]
    post_t = at[k:]
    post_y = ay[k:]
    if not post_y:
        return "step_stable", _mid(at, k)
    t0, t1 = post_t[0], post_t[-1]
    span = t1 - t0
    thirds = []
    for lo_f, hi_f in ((0.0, 1.0 / 3.0), (1.0 / 3.0, 2.0 / 3.0), (2.0 / 3.0, 1.0001)):
        seg = [yy for tt, yy in zip(post_t, post_y) if lo_f * span <= tt - t0 < hi_f * span]
        thirds.append(med(seg) if seg else med(post_y))
    first, mid, last = thirds
    pre75 = sorted(pre)[int(0.75 * (len(pre) - 1))]
    peak = max(post_y)
    if (
        peak - pre75 > 0.10
        and last - pre75 < 0.3 * (peak - pre75)
        and last - pre75 < 0.15
    ):
        return "spike_recovery", _mid(at, run_start) if run_start is not None else _mid(at, k)
    if (last - first) > 0.10:
        return "sustained_rise", _rise_onset(at, ay, k)
    return "step_stable", _mid(at, k)


def _mid(at, k):
    """Midpoint of the two readings bracketing split index k."""
    if k <= 0:
        return at[0]
    if k >= len(at):
        return at[-1]
    return (at[k - 1] + at[k]) / 2.0


def _confirm(at, k):
    """A change at split k needs >= 6 readings spanning >= 10 days
    before it and >= 7 readings spanning >= 14 days after it."""
    pre = at[:k]
    post = at[k:]
    return (
        len(pre) >= 6
        and len(post) >= 7
        and len(pre) >= 2
        and len(post) >= 2
        and (pre[-1] - pre[0]) >= 10.0
        and (post[-1] - post[0]) >= 14.0
    )


def _tail_or_no_change(at, ay):
    """Rule C: a clear upward departure only at the very end, with
    2-5 elevated active readings and the tail under 7 days, is
    insufficient_data; otherwise no_change."""
    m = len(at)
    yf = median_filter(ay, 5)
    base = med(ay[: max(6, m // 3)])
    thr = base + 0.10
    elevated = [i for i in range(m) if yf[i] > thr]
    if not elevated:
        return "no_change", None
    # The elevated readings must form a tail: the last one is the last
    # reading, and there are 2-5 of them, all near the end.
    tail = [i for i in elevated if i >= m - 5]
    if len(tail) >= 2 and tail[-1] == m - 1:
        first_tail = tail[0]
        # Departure point: midpoint between the last pre-departure
        # reading and the first elevated tail reading.
        dep = (at[first_tail - 1] + at[first_tail]) / 2.0 if first_tail > 0 else at[0]
        if at[-1] - dep < 7.0:
            return "insufficient_data", None
    return "no_change", None


def _rise_onset(at, ay, k):
    """Onset of a sustained rise: the first time the median-filtered
    series durably exceeds the pre-change level.

    The baseline is the median of the pre-split readings excluding the
    last 8: for a gradual rise the rank split lands mid-rise, so the
    readings just before it are already elevated and would inflate the
    baseline. The threshold is the baseline plus a noise margin
    (max(0.04, 2x MAD)). A crossing counts only if the following 10
    readings stay above it, so brief transients and cycle peaks are
    rejected. Falls back to the split boundary if no durable crossing
    is found."""
    yf = median_filter(ay, 3)
    nb = max(6, k - 8)
    base = med(ay[:nb])
    noise = mad(ay[:nb], base) or 0.02
    thr = base + max(0.04, 2 * noise)
    for i in range(1, len(yf)):
        if yf[i] > thr:
            nxt = yf[i : i + 10]
            if len(nxt) >= 3 and med(nxt) > thr:
                return (at[i - 1] + at[i]) / 2.0
    return _mid(at, k)


# ------------------------------------------------------------------- driver


def process_case(data):
    ts = data.get("timestamps")
    vs = data.get("values")
    if not isinstance(ts, list) or not isinstance(vs, list):
        return {"label": "insufficient_data", "onset_time": None}
    ts = [float(x) for x in ts]
    vs = [float(x) for x in vs]
    if len(ts) != len(vs) or len(ts) == 0:
        return {"label": "insufficient_data", "onset_time": None}
    label, onset = classify(ts, vs)
    if onset is not None:
        onset = round(float(onset), 6)
        # Keep the onset inside the input time range.
        onset = max(min(onset, max(ts)), min(ts))
        onset = round(float(onset), 6)
    return {"label": label, "onset_time": onset}


def main(argv):
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR")
    if not in_dir:
        in_dir = argv[1] if len(argv) > 1 else "."
    if not out_dir:
        out_dir = argv[2] if len(argv) > 2 else "."
    if os.path.isfile(in_dir):
        names = [os.path.basename(in_dir)]
        in_dir = os.path.dirname(in_dir) or "."
    else:
        names = sorted(fn for fn in os.listdir(in_dir) if fn.endswith(".in"))
    os.makedirs(out_dir, exist_ok=True)
    for name in names:
        stem = name[: -len(".in")] if name.endswith(".in") else name
        with open(os.path.join(in_dir, name), "r", encoding="utf-8") as f:
            data = json.load(f)
        result = process_case(data)
        out_path = os.path.join(out_dir, stem + ".out")
        with open(out_path, "w", encoding="utf-8") as f:
            f.write(json.dumps(result, separators=(",", ":")) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
