#!/usr/bin/env python
# -*- coding: utf-8 -*-

import os
import re
from datetime import timedelta
import numpy as np
import cftime
from compliance_checker.base import BaseCheck, TestCtx
from checks.time_checks.time_constants import FREQ_INC, AVERAGE_CORRECTION_FREQ
from checks.time_checks.reporting import (
    count_phrase,
    format_time_interval,
    format_time_value,
)
from checks.utils import add_time_increment, severity_word

NDECIMALS = 6
_TIME_RANGE_RE = re.compile(r"_(\d{4,14})-(\d{4,14})(?:-clim)?\.nc$", re.IGNORECASE)
_TIME_UNIT_RE = re.compile(r"^\s*([A-Za-z_]+)\s+since\b", re.IGNORECASE)
_TIME_CELL_METHOD_RE = re.compile(r"(?:^|\s)time:\s*([A-Za-z_]+)", re.IGNORECASE)
_USE_FILE_CELL_METHODS = object()


class RepresentativeIntervalError(ValueError):
    """Raised when a coarse representative time has no unique interval."""


def _round(arr: np.ndarray, ndecs: int) -> np.ndarray:
    # Round (not truncate) to ``ndecs`` decimal places before comparison.
    # ``np.trunc`` was used here previously, but it floors toward zero and
    # is sensitive to round-trip float64 precision: a theoretical value
    # computed as ``first + i*step`` accumulates a per-index epsilon
    # (~5e-17) that, after multiplying by 1e6, falls just below the next
    # integer and trunc drops it. The file's stored value can be exact at
    # the same precision, so the two land in different 1e-6 buckets and a
    # phantom mismatch fires even though the values agree at well below
    # the check's resolution. ``np.round`` (banker's rounding to nearest
    # even) is unaffected by ulp-level precision drift.
    f = 10.0 ** int(ndecs)
    return np.round(arr * f) / f


def _get_ds_path(ds) -> str:
    if hasattr(ds, "filepath"):
        try:
            return ds.filepath()
        except Exception:
            pass
    return getattr(ds, "filename", "") or ""


def _parse_filename_start(filepath: str):
    """
    Extract start boundary from filename time range.
    """
    fname = os.path.basename(filepath or "")
    m = _TIME_RANGE_RE.search(fname)
    if not m:
        return None
    s = m.group(1)

    y = int(s[0:4])
    mo = int(s[4:6]) if len(s) >= 6 else 1
    d = int(s[6:8]) if len(s) >= 8 else 1
    hh = int(s[8:10]) if len(s) >= 10 else 0
    mm = int(s[10:12]) if len(s) >= 12 else 0
    ss = int(s[12:14]) if len(s) >= 14 else 0
    return (y, mo, d, hh, mm, ss)


def _resolve_table_id(ds) -> str:
    try:
        t = str(ds.getncattr("table_id"))
        return t.split()[-1] if " " in t else t
    except Exception:
        return "None"


def _resolve_frequency(ds) -> str | None:
    try:
        return str(ds.getncattr("frequency"))
    except Exception:
        return None


def _resolve_target_variable(ds) -> str | None:
    try:
        vid = ds.getncattr("variable_id")
        if vid in ds.variables:
            return str(vid)
    except Exception:
        pass

    base = os.path.basename(_get_ds_path(ds))
    if "_" in base:
        cand = base.split("_")[0]
        if cand in ds.variables:
            return cand

    for vname, var in ds.variables.items():
        if vname == "time":
            continue
        if "time" in getattr(var, "dimensions", ()):
            return vname

    return None


def _is_instantaneous(ds, target_var: str | None, freq_id: str) -> bool:
    cm = ""
    if target_var and target_var in ds.variables:
        cm = str(getattr(ds.variables[target_var], "cell_methods", "") or "").lower()

    if "time: point" in cm:
        return True
    # Any explicit non-point time cell method describes an interval statistic
    # (mean, minimum, maximum, sum, etc.) whose representative time is centered.
    if "time:" in cm:
        return False
    if freq_id in set(AVERAGE_CORRECTION_FREQ):
        return False
    return True


def _expected_time_sampling(
    cell_methods, freq_id: str
) -> tuple[bool | None, str | None]:
    """Derive one point/interval interpretation from all permitted values."""
    if isinstance(cell_methods, str):
        allowed = [cell_methods]
    else:
        allowed = list(cell_methods or [])
    allowed = [str(value).strip() for value in allowed if str(value).strip()]
    if not allowed:
        return None, "the known branded variable does not define cell_methods"

    interpretations = set()
    for value in allowed:
        # Parenthetical interval information and comments do not change whether
        # the time coordinate represents a point or an interval statistic.
        without_comments = re.sub(r"\([^)]*\)", "", value)
        methods = _TIME_CELL_METHOD_RE.findall(without_comments)
        if methods:
            interpretations.update(method.lower() == "point" for method in methods)
        else:
            interpretations.add(freq_id not in set(AVERAGE_CORRECTION_FREQ))

    if len(interpretations) != 1:
        return (
            None,
            "the permitted cell_methods values imply both point and interval "
            f"time sampling: {allowed!r}",
        )
    return interpretations.pop(), None


def _fixed_step_num(d0, d1, units: str, calendar: str) -> float:
    """Return a fixed increment in file units without epoch cancellation."""
    match = _TIME_UNIT_RE.match(units)
    if match is None:
        raise ValueError(f"Unsupported time units {units!r}")

    # Subtracting two large absolute date2num values introduces a tiny error
    # that grows with every step. Use the same unit with d0 as a local origin,
    # where the subtraction is between zero and one small increment.
    local_units = f"{match.group(1)} since {d0}"
    local_values = cftime.date2num([d0, d1], units=local_units, calendar=calendar)
    return float(local_values[1] - local_values[0])


def _midpoint_num(d0, d1, units: str, calendar: str) -> float:
    n0 = float(cftime.date2num(d0, units=units, calendar=calendar))
    n1 = float(cftime.date2num(d1, units=units, calendar=calendar))
    return 0.5 * (n0 + n1)


def _representative_interval_start(
    representative_value: float,
    increment: int,
    unit: str,
    units: str,
    calendar: str,
):
    """Find the calendar-aligned interval represented by a coarse timestamp."""
    representative = cftime.num2date(
        representative_value,
        units=units,
        calendar=calendar,
        only_use_cftime_datetimes=True,
    )
    candidates = []
    if unit == "years":
        for offset in range(-increment, 1):
            try:
                candidates.append(
                    cftime.datetime(
                        representative.year + offset, 1, 1, calendar=calendar
                    )
                )
            except ValueError:
                continue
    elif unit == "months":
        representative_month = representative.year * 12 + representative.month - 1
        for offset in range(-increment, 1):
            ordinal = representative_month + offset
            try:
                candidates.append(
                    cftime.datetime(
                        ordinal // 12, ordinal % 12 + 1, 1, calendar=calendar
                    )
                )
            except ValueError:
                continue
    else:
        raise ValueError(f"Unsupported calendar-dependent increment unit {unit!r}")

    expected = _round(np.asarray([representative_value]), NDECIMALS)[0]
    matches = []
    for candidate in candidates:
        interval_end = add_time_increment(candidate, increment, unit, calendar)
        midpoint = _midpoint_num(candidate, interval_end, units, calendar)
        if _round(np.asarray([midpoint]), NDECIMALS)[0] == expected:
            matches.append(candidate)

    if len(matches) != 1:
        display_unit = unit[:-1] if unit.endswith("s") else unit
        raise RepresentativeIntervalError(
            f"found {len(matches)} calendar-aligned {increment}-{display_unit} intervals "
            "with the first time value as their midpoint"
        )
    return matches[0]


def _check_declared_bounds_midpoints(
    ctx,
    ds,
    time_var,
    report_mismatch=True,
    bounds_name=None,
    climatology_type=None,
) -> tuple[bool, np.ndarray | None]:
    """Check time values against declared regular or climatological bounds.

    Return whether structurally usable bounds were checked and, when readable,
    their numeric values. Presence, existence, and shape errors remain
    owned by the coordinate and CF bounds checks; TIME001 does not repeat them.
    """
    climatology_name = str(getattr(time_var, "climatology", "") or "")
    if bounds_name is None:
        bounds_name = climatology_name or str(getattr(time_var, "bounds", "") or "")
    if not bounds_name or bounds_name not in ds.variables:
        return False, None
    bounds_var = ds.variables[bounds_name]
    if (
        bounds_var.ndim != 2
        or bounds_var.shape != (time_var.shape[0], 2)
        or bounds_var.dimensions[0] != time_var.dimensions[0]
    ):
        return False, None
    try:
        actual = np.ma.asarray(time_var[:], dtype="float64")
        bounds = np.ma.asarray(bounds_var[:], dtype="float64")
    except (TypeError, ValueError, IndexError):
        return False, None
    actual = actual.filled(np.nan).reshape(-1)
    bounds = bounds.filled(np.nan)
    usable = np.all(np.isfinite(bounds), axis=1)
    if not np.all(usable):
        affected = np.flatnonzero(~usable)
        index = int(affected[0])
        units = time_var.units
        calendar = getattr(time_var, "calendar", "standard")
        agreement = "contains" if len(affected) == 1 else "contain"
        ctx.add_failure(
            f"{count_phrase(len(affected), bounds_name + ' interval')} {agreement} missing or non-finite "
            f"values, so their time midpoints cannot be verified. At the first "
            f"incident, index {index}, the interval is "
            f"{format_time_interval(bounds[index], units=units, calendar=calendar, decimals=NDECIMALS)}."
        )
    expected = 0.5 * (bounds[:, 0] + bounds[:, 1])
    if climatology_type in {"monthly_climatology", "daily_cycle"}:
        units = time_var.units
        calendar = getattr(time_var, "calendar", "standard")
        expected = _climatology_midpoints(
            actual, bounds, units, calendar, climatology_type, ctx
        )
        usable &= np.isfinite(expected)
    rounded_actual = _round(actual, NDECIMALS)
    rounded_expected = _round(expected, NDECIMALS)
    midpoint_matches = rounded_actual == rounded_expected
    if climatology_type == "monthly_climatology":
        # CF requires a representative climatological timestamp rather than a
        # particular midpoint algorithm. A whole-envelope midpoint is also
        # representative when it remains in the contributing month; reject it
        # when the multi-year span places it in another part of the year.
        midpoint_matches |= _monthly_envelope_midpoint_matches(
            actual,
            bounds,
            time_var.units,
            getattr(time_var, "calendar", "standard"),
        )
    bad = np.where(usable & ~midpoint_matches)[0]
    if climatology_type:
        bad = np.union1d(
            bad, np.where(usable & ((actual < bounds[:, 0]) | (actual > bounds[:, 1])))[0]
        )
    if bad.size and report_mismatch:
        index = int(bad[0])
        kind = (
            climatology_type.replace("_", " ")
            if climatology_type else ("climatology" if climatology_name else "bounds")
        )
        units = time_var.units
        calendar = getattr(time_var, "calendar", "standard")
        if climatology_type == "monthly_climatology":
            agreement = "its" if bad.size == 1 else "their"
            verb = "is" if bad.size == 1 else "are"
            summary = (
                f"{bad.size} time value{'s' if bad.size != 1 else ''} {verb} not "
                f"representative of {agreement} monthly climatology "
                f"interval{'s' if bad.size != 1 else ''}"
            )
        elif bad.size == 1:
            summary = f"1 time value does not match the midpoint of its {kind} interval"
        else:
            summary = (
                f"{bad.size} time values do not match the midpoints of their "
                f"{kind} intervals"
            )
        detail = ""
        policy = ""
        if climatology_type == "monthly_climatology":
            detail = " " + _monthly_climatology_mismatch_detail(
                actual[index], expected[index], bounds[index], units, calendar
            )
            policy = (
                " A monthly climatology time value must represent the "
                "contributing month. It may be the midpoint of that month in "
                "a representative year, or the midpoint between the "
                "climatology-bound endpoints if that value remains in the "
                "represented month."
            )
        else:
            detail = (
                " The expected midpoint is "
                f"{format_time_value(expected[index], units=units, calendar=calendar, decimals=NDECIMALS)}."
            )
        ctx.add_failure(
            f"{summary}. First incident at index {index}: "
            f"the file contains {format_time_value(actual[index], units=units, calendar=calendar, decimals=NDECIMALS)}."
            f"{detail} The declared {kind} interval is "
            f"{format_time_interval(bounds[index], units=units, calendar=calendar, decimals=NDECIMALS)}."
            f"{policy}"
        )
    return True, bounds


def _climatology_boundary_date(value, date, units, calendar, *, monthly=False, step=1):
    """Snap only boundaries equal at the regular TIME001 comparison precision.

    Work in the file's units, not with a separate tolerance in seconds. This
    also prevents tiny offsets before midnight/month start selecting the wrong
    contributing day/month. Only the local calculation changes, not the file.
    """
    if monthly:
        start = date.replace(day=1, hour=0, minute=0, second=0, microsecond=0)
        candidates = [start, add_time_increment(start, 1, "months", calendar)]
    else:
        start = date.replace(hour=0, minute=0, second=0, microsecond=0)
        seconds = (date - start).total_seconds()
        candidates = [start + timedelta(seconds=round(seconds / step) * step)]
    expected = np.asarray(cftime.date2num(candidates, units=units, calendar=calendar))
    matches = np.flatnonzero(_round(expected, NDECIMALS) == _round(value, NDECIMALS))
    if matches.size:
        return candidates[int(matches[0])]
    if date in candidates:
        # Decoding can itself round away a small difference, especially when
        # units are seconds. Do not let that bypass the numeric comparison.
        raise ValueError("time boundary differs from the expected boundary at the configured numeric precision")
    return date


def _climatology_midpoints(actual, bounds, units, calendar, kind, ctx):
    """Report invalid intervals with a count and the first concrete example."""
    result = np.full(len(actual), np.nan)
    failures = 0
    first = None
    for index, (value, pair) in enumerate(zip(actual, bounds)):
        if not np.all(np.isfinite(pair)):
            continue  # Already reported by the missing-bounds guard.
        try:
            result[index] = _contributing_midpoints([value], [pair], units, calendar, kind)[0]
        except (ValueError, OverflowError, TypeError) as exc:
            failures += 1
            if first is None:
                first = (index, pair, str(exc))
    if first is not None:
        index, pair, reason = first
        interval = format_time_interval(
            pair, units=units, calendar=calendar, decimals=NDECIMALS
        )
        ctx.add_failure(
            f"{count_phrase(failures, 'climatology interval')} could not be interpreted. "
            f"First incident at index {index}: the declared interval is {interval}. "
            f"Reason: {reason}. Midpoint verification was skipped for these intervals."
        )
    return np.asarray(result)


def _monthly_envelope_midpoint_matches(actual, bounds, units, calendar):
    """Accept an envelope midpoint only if it still represents the requested month."""
    envelope_midpoints = np.mean(bounds, axis=1)
    numeric_matches = (
        _round(actual, NDECIMALS) == _round(envelope_midpoints, NDECIMALS)
    )
    result = np.zeros(len(actual), dtype=bool)
    for index in np.flatnonzero(numeric_matches):
        try:
            month = cftime.num2date(
                envelope_midpoints[index], units=units, calendar=calendar
            ).month
            required_month = cftime.num2date(
                bounds[index, 0], units=units, calendar=calendar
            ).month
        except (ValueError, OverflowError, TypeError):
            continue
        result[index] = month == required_month
    return result


def _monthly_climatology_mismatch_detail(
    actual, expected, bounds, units, calendar
):
    """Explain which month a rejected monthly climatology value represents."""
    try:
        actual_date = cftime.num2date(actual, units=units, calendar=calendar)
        lower_date = cftime.num2date(bounds[0], units=units, calendar=calendar)
        endpoint_midpoint = float(np.mean(bounds))
    except (ValueError, OverflowError, TypeError):
        return ""

    represented_month = lower_date.strftime("%B")
    details = []
    if (
        _round(np.asarray([actual]), NDECIMALS)[0]
        == _round(np.asarray([endpoint_midpoint]), NDECIMALS)[0]
        and actual_date.month != lower_date.month
    ):
        details.append(
            "This is the midpoint between the climatology-bound endpoints, "
            f"but it falls in {actual_date.strftime('%B')} while the interval "
            f"represents {represented_month}."
        )
    details.append(
        f"One valid representative {represented_month} midpoint in the stored "
        f"timestamp's year is {format_time_value(expected, units=units, calendar=calendar, decimals=NDECIMALS)}."
    )
    return " ".join(details)


def _contributing_midpoints(actual, bounds, units, calendar, kind):
    """Use a contributing month/day, not the midpoint of a multi-year envelope.

    The representative year/day comes from the time value. The bounds provide
    the month or clock interval, including intervals crossing New Year/midnight.
    """
    result = []
    for value, pair in zip(actual, bounds):
        stamp = cftime.num2date(value, units, calendar)
        lower, upper = cftime.num2date(pair, units, calendar)
        lower, upper = [
            _climatology_boundary_date(number, date, units, calendar,
                                      monthly=kind == "monthly_climatology")
            for number, date in zip(pair, (lower, upper))
        ]
        if upper <= lower:
            raise ValueError("climatology bounds must increase")
        if kind == "monthly_climatology":
            # Each entry represents one month in any contributing year.
            lower_fields = (lower.day, lower.hour, lower.minute, lower.second, lower.microsecond)
            if lower_fields != (1, 0, 0, 0, 0):
                raise ValueError("monthly climatology must start at a month boundary")
            start = lower.replace(year=stamp.year)
            end = add_time_increment(start, 1, "months", calendar)
            upper_fields = (upper.month, upper.day, upper.hour, upper.minute, upper.second, upper.microsecond)
            if upper_fields != (end.month, 1, 0, 0, 0, 0):
                raise ValueError(
                    "monthly climatology must end at the next month boundary in its final year"
                )
        else:
            start = lower.replace(year=stamp.year, month=stamp.month, day=stamp.day)
            end = upper.replace(year=stamp.year, month=stamp.month, day=stamp.day)
            if end <= start:
                end += timedelta(days=1)
            if stamp < start:
                start -= timedelta(days=1)
                end -= timedelta(days=1)
        result.append(float(np.mean(cftime.date2num([start, end], units, calendar))))
    return np.asarray(result)


def _check_daily_cycle_intervals(ctx, bounds, units, calendar, increment, frequency):
    """Check clock intervals, ignoring the days separating contributing samples."""
    count, unit = increment
    seconds_per_unit = {"seconds": 1, "minutes": 60, "hours": 3600, "days": 86400}
    step = float(count) * seconds_per_unit.get(unit, 0)
    if not 0 < step <= 86400 or 86400 % step:
        ctx.add_failure(
            f"Cannot verify daily-cycle boundaries for increment {count} {unit}: "
            "the increment must divide one day into equal clock intervals."
        )
        return
    dates, indices = [], []
    for index, pair in enumerate(bounds):
        if not np.all(np.isfinite(pair)) or pair[1] <= pair[0]:
            continue
        try:
            date_pair = cftime.num2date(pair, units=units, calendar=calendar)
            dates.append([
                _climatology_boundary_date(value, date, units, calendar, step=step)
                for value, date in zip(pair, date_pair)
            ])
            indices.append(index)
        except (ValueError, OverflowError, TypeError):
            continue  # The contributing-midpoint check reports interpretation errors.
    if not dates:
        return
    clocks = np.asarray([
        [date.hour * 3600 + date.minute * 60 + date.second + date.microsecond / 1e6
         for date in pair] for pair in dates
    ])
    # Equal clock endpoints represent a full day, not an empty interval.
    widths = (clocks[:, 1] - clocks[:, 0]) % 86400
    widths[widths == 0] = 86400
    aligned = np.all(clocks == np.round(clocks / step) * step, axis=1)
    bad = np.flatnonzero(~aligned | (widths != step))
    if bad.size:
        local_index = int(bad[0])
        index = indices[local_index]
        agreement = "has" if bad.size == 1 else "have"

        def clock_text(seconds):
            hours, remainder = divmod(seconds % 86400, 3600)
            minutes, seconds = divmod(remainder, 60)
            clock = f"{int(hours):02d}:{int(minutes):02d}"
            if seconds:
                clock += f":{seconds:09.6f}".rstrip("0").rstrip(".")
            return clock

        def duration_text(seconds):
            for size, name in ((86400, "day"), (3600, "hour"), (60, "minute"), (1, "second")):
                if seconds >= size and (size == 1 or seconds % size == 0):
                    value = seconds / size
                    return f"{value:g} {name}{'' if value == 1 else 's'}"

        if step == 3600:
            boundaries = "on full hours"
        elif step == 86400:
            boundaries = "at midnight"
        else:
            examples = ", ".join(clock_text(i * step) for i in range(min(3, int(86400 / step))))
            boundaries = f"at times such as {examples}, repeating from midnight"
        duration = duration_text(step)
        start, end = clocks[local_index]
        detail = (
            f"These bounds describe a daily interval from {clock_text(start)} "
            f"to {clock_text(end)}"
        )
        if end <= start:
            detail += " the following day"
        if widths[local_index] != step:
            detail += f", lasting {duration_text(widths[local_index])} instead of {duration}."
            if not aligned[local_index]:
                detail += f" Its endpoints are also not {boundaries}."
        else:
            detail += f". Its duration is correct, but its endpoints are not {boundaries}."
        ctx.add_failure(
            f"{count_phrase(bad.size, 'daily-cycle interval')} {agreement} incorrect start or end times. "
            f"For frequency {frequency!r}, each contributing interval must last "
            f"{duration} and start and end {boundaries}. "
            f"First incident at index {index}: the declared bounds are "
            f"{format_time_interval(bounds[index], units=units, calendar=calendar, decimals=NDECIMALS)}. "
            f"{detail}"
        )


def _parse_freq_token(token: str):
    """
    Parse TOML fallback tokens (e.g. 30m, 1h, 1D, 1M, 1Y).
    'm' = minutes, 'M' = months.
    """
    if not token:
        return None
    m = re.match(r"^\s*(\d+)\s*([smhDMY])\s*$", str(token).strip())
    if not m:
        return None
    val = int(m.group(1))
    u = m.group(2)

    if u == "s":
        return val, "seconds"
    if u == "m":
        return val, "minutes"
    if u == "h":
        return val, "hours"
    if u == "D":
        return val, "days"
    if u == "M":
        return val, "months"
    if u == "Y":
        return val, "years"
    return None


def _resolve_increment(
    table_id: str,
    freq_id: str,
    fallback_freq: dict | None,
    increment_mapping: dict | None = None,
):
    """
    Resolution order:
      1) project-local mapping supplied by the checker instance
      2) built-in nctime mapping: (table_id, freq_id)
      3) built-in nctime mapping: ('None', freq_id)
      4) TOML fallback: frequency[freq_id] -> token -> (val, unit)
    """
    if increment_mapping:
        if (table_id, freq_id) in increment_mapping:
            return increment_mapping[(table_id, freq_id)]
        if ("None", freq_id) in increment_mapping:
            return increment_mapping[("None", freq_id)]
    if (table_id, freq_id) in FREQ_INC:
        return FREQ_INC[(table_id, freq_id)]
    if ("None", freq_id) in FREQ_INC:
        return FREQ_INC[("None", freq_id)]
    if fallback_freq and freq_id in fallback_freq:
        return _parse_freq_token(fallback_freq[freq_id])
    return None


def check_time_squareness(
    ds,
    severity=BaseCheck.HIGH,
    calendar="",
    ref_time_units="",
    frequency=None,
    expected_cell_methods=_USE_FILE_CELL_METHODS,
    report_structural_prerequisites=False,
    report_units_prerequisite=True,
    report_bounds_prerequisites=True,
    report_frequency_prerequisite=True,
    increment_mapping=None,
    filename_structure_delegated=False,
    expected_is_climatology=None,
    climatology_type=None,
):
    """
    TIME001: Time axis check for a single file.

    - Declared regular bounds: configured interval spacing and coordinate midpoint
    - Climatological bounds: project-configured contributing-period midpoint
    - Primary: FREQ_INC (table_id, frequency)
    - Start: filename start boundary
    - Sampling semantics: permitted branded-variable cell_methods when supplied,
      otherwise the file metadata used by legacy/direct callers
    - Optional policy: calendar / ref_time_units equality checks
    """
    ctx = TestCtx(severity, "[TIME001] Check Time Squareness ")

    if "time" not in ds.variables:
        if report_structural_prerequisites:
            ctx.add_failure(
                "Coordinate variable 'time' is missing, so TIME001 could not be "
                "evaluated."
            )
            return [ctx.to_result()]
        return []

    time_var = ds.variables["time"]
    if time_var.ndim != 1:
        if report_structural_prerequisites:
            ctx.add_failure(
                "Coordinate variable 'time' is not one-dimensional, so TIME001 "
                f"could not be evaluated; found dimensions {list(time_var.dimensions)}."
            )
            return [ctx.to_result()]
        return []  # Coordinate identity checks own the invalid time shape.
    units = getattr(time_var, "units", "") or ""
    cal = getattr(time_var, "calendar", "standard") or "standard"

    if calendar and str(cal) != str(calendar):
        ctx.add_failure(f"time.calendar='{cal}' differs from expected '{calendar}'.")
    if ref_time_units and str(units).strip() != str(ref_time_units).strip():
        ctx.add_failure(
            f"time.units='{units}' differs from expected '{ref_time_units}'."
        )

    if not units:
        if not report_units_prerequisite:
            return []
        ctx.add_failure("Missing time.units; cannot rebuild theoretical axis.")
        return [ctx.to_result()]

    try:
        # Validate the encoding independently of the file's potentially very
        # large numerical dates.  Value zero is sufficient to validate units
        # syntax and the calendar without imposing a datetime range limit.
        cftime.num2date(0.0, units=units, calendar=cal)
    except Exception as exc:
        if not report_units_prerequisite:
            return []
        ctx.add_failure(
            f"Invalid time units or calendar; TIME001 cannot rebuild the axis. "
            f"Technical reason: {type(exc).__name__}: {exc}"
        )
        return [ctx.to_result()]

    raw_time = np.ma.asarray(time_var[:])
    if raw_time.size == 0:
        ctx.add_failure("Time axis is empty.")
        return [ctx.to_result()]
    if np.ma.is_masked(raw_time):
        missing = np.where(np.ma.getmaskarray(raw_time).reshape(-1))[0]
        index = int(missing[0])
        agreement = "is" if len(missing) == 1 else "are"
        ctx.add_failure(
            f"{count_phrase(len(missing), 'time value')} {agreement} missing, so the time axis "
            f"cannot be verified. The first incident is at index {index}, with "
            f"{format_time_value(raw_time.reshape(-1)[index], units=units, calendar=cal, decimals=NDECIMALS)}."
        )
        return [ctx.to_result()]

    is_climatology = (
        bool(getattr(time_var, "climatology", "") or "")
        if expected_is_climatology is None else expected_is_climatology
    )
    declared_name = str(
        getattr(time_var, "climatology" if is_climatology else "bounds", "") or ""
    )
    if is_climatology and not climatology_type:
        ctx.add_failure(
            "TIME001 cannot interpret the requested climatological time coordinate: "
            "no climatology type is configured for its vocabulary ID."
        )
        return [ctx.to_result()]
    if is_climatology and not declared_name:
        if report_bounds_prerequisites:
            ctx.add_failure(
                "The requested climatological time coordinate has no climatology "
                "attribute, so TIME001 cannot verify it."
            )
        return [ctx.to_result()] if ctx.messages else []
    if declared_name:
        bounds_var = ds.variables.get(declared_name)
        bounds_error = None
        if bounds_var is None:
            bounds_error = f"referenced variable {declared_name!r} is absent"
        elif (
            bounds_var.ndim != 2
            or bounds_var.shape != (time_var.shape[0], 2)
            or bounds_var.dimensions[0] != time_var.dimensions[0]
        ):
            bounds_error = (
                f"{declared_name!r} must have dimensions "
                f"({time_var.dimensions[0]!r}, <size-2>); found "
                f"{list(bounds_var.dimensions)} with shape {bounds_var.shape}"
            )
        if bounds_error:
            if not report_bounds_prerequisites:
                return []
            ctx.add_failure(
                f"The declared time bounds are structurally invalid: {bounds_error}. "
                "TIME001 could not evaluate their spacing or midpoint placement."
            )
            return [ctx.to_result()]

    midpoint_checked, declared_bounds = _check_declared_bounds_midpoints(
        ctx,
        ds,
        time_var,
        report_mismatch=is_climatology and climatology_type != "monthly_daily_statistics",
        bounds_name=declared_name,
        climatology_type=climatology_type if is_climatology else None,
    )
    if midpoint_checked and declared_bounds is None:
        return [ctx.to_result()]
    if is_climatology and climatology_type != "monthly_daily_statistics":
        # Daily statistics use successive regular periods below. Monthly
        # climatologies and daily cycles instead repeat contributing intervals.
        if climatology_type == "daily_cycle" and declared_bounds is not None:
            freq_id = _resolve_frequency(ds)
            if not freq_id:
                if report_frequency_prerequisite:
                    ctx.add_failure(
                        "Missing global attribute 'frequency'; cannot resolve expected step."
                    )
                return [ctx.to_result()] if ctx.messages else []
            table_id = _resolve_table_id(ds)
            increment = _resolve_increment(
                table_id, freq_id, frequency or {}, increment_mapping=increment_mapping
            )
            if not increment:
                ctx.add_failure(
                    f"Cannot resolve increment for (table_id={table_id}, frequency={freq_id})."
                )
            else:
                _check_daily_cycle_intervals(ctx, declared_bounds, units, cal, increment, freq_id)
        if midpoint_checked and not ctx.messages:
            ctx.add_pass()
        return [ctx.to_result()]

    freq_id = _resolve_frequency(ds)
    if not freq_id:
        if not report_frequency_prerequisite:
            return [ctx.to_result()] if ctx.messages else []
        ctx.add_failure(
            "Missing global attribute 'frequency'; cannot resolve expected step."
        )
        return [ctx.to_result()]

    table_id = _resolve_table_id(ds)
    inc = _resolve_increment(
        table_id,
        freq_id,
        frequency or {},
        increment_mapping=increment_mapping,
    )
    if not inc:
        ctx.add_failure(
            f"Cannot resolve increment for (table_id={table_id}, frequency={freq_id})."
        )
        return [ctx.to_result()]

    inc_val, inc_unit = int(inc[0]), str(inc[1])
    # Avoid adding a second midpoint offset when the filename label already
    # represents the sample time, exactly for subdaily data or approximately
    # for multi-unit intervals such as decadal means.
    subdaily_label = inc_unit in {"hours", "minutes", "seconds"}
    coarse_representative_label = inc_val > 1 and not subdaily_label
    label_is_representative = subdaily_label or coarse_representative_label

    # Start boundary from filename
    start_tuple = _parse_filename_start(_get_ds_path(ds))
    if not start_tuple:
        if filename_structure_delegated:
            # Midpoint validation above is independent of the filename. Keep
            # any such finding while leaving only the parsing failure to FILE001.
            return [ctx.to_result()] if ctx.messages else []
        ctx.add_failure("Cannot parse filename time range start (_YYYY..-YYYY..nc).")
        return [ctx.to_result()]

    try:
        start_boundary = cftime.datetime(*start_tuple, calendar=cal)
    except Exception as exc:
        ctx.add_failure(
            f"Cannot interpret filename time-range start {start_tuple} using "
            f"calendar {cal!r}. Technical reason: {type(exc).__name__}: {exc}"
        )
        return [ctx.to_result()]

    # Instantaneous vs interval sampling. Project plugins supply the registry
    # values; the file fallback remains for direct/legacy callers.
    target = _resolve_target_variable(ds)
    if expected_cell_methods is _USE_FILE_CELL_METHODS:
        instantaneous = _is_instantaneous(ds, target, freq_id)
    else:
        instantaneous, reason = _expected_time_sampling(expected_cell_methods, freq_id)
        if instantaneous is None:
            ctx.add_failure(
                "TIME001 cannot determine the required time sampling because "
                f"{reason}; the dependent axis check was skipped."
            )
            return [ctx.to_result()]
    use_midpoint = not instantaneous

    # Read actual time axis
    actual = np.asarray(raw_time, dtype=float)

    if actual.size == 0:
        ctx.add_failure("Time axis is empty.")
        return [ctx.to_result()]

    # Build theoretical axis in numeric space (file units)
    theo = np.zeros(actual.size, dtype=float)
    theo_bounds = None
    variable_step = inc_unit in ("months", "years")
    bounds_available = use_midpoint and declared_bounds is not None

    try:
        if bounds_available:
            theo_bounds = np.zeros_like(declared_bounds, dtype=float)

        if not variable_step:
            # The size of a fixed increment can be established near the filename
            # date. Keep a representative-time anchor numeric so very large
            # offsets need not pass through cftime's finite datetime range.
            d0 = start_boundary
            d1 = add_time_increment(d0, inc_val, inc_unit, cal)
            reference_n0 = float(cftime.date2num(d0, units=units, calendar=cal))
            step_num = _fixed_step_num(d0, d1, units, cal)
            n0 = (
                float(actual[0]) - step_num / 2.0
                if use_midpoint and label_is_representative
                else reference_n0
            )
            n1 = n0 + step_num
            if use_midpoint:
                first = (n0 + n1) / 2.0
            else:
                first = n0
            offsets = np.arange(actual.size, dtype=float) * float(step_num)
            theo = first + offsets
            if bounds_available:
                theo_bounds[:, 0] = n0 + offsets
                theo_bounds[:, 1] = n1 + offsets
        else:
            # Advancing a midpoint can drift when adjacent calendar cells contain
            # different numbers of days; rebuild from the first cell boundary.
            if use_midpoint and label_is_representative:
                cur = _representative_interval_start(
                    actual[0],
                    inc_val,
                    inc_unit,
                    units=units,
                    calendar=cal,
                )
            else:
                cur = start_boundary
            for i in range(actual.size):
                nxt = add_time_increment(cur, inc_val, inc_unit, cal)
                cur_num = float(cftime.date2num(cur, units=units, calendar=cal))
                nxt_num = float(cftime.date2num(nxt, units=units, calendar=cal))
                theo[i] = 0.5 * (cur_num + nxt_num) if use_midpoint else cur_num
                if bounds_available:
                    theo_bounds[i] = (cur_num, nxt_num)
                cur = nxt
    except RepresentativeIntervalError as exc:
        display_unit = inc_unit[:-1] if inc_unit.endswith("s") else inc_unit
        ctx.add_failure(
            f"The first time value "
            f"{format_time_value(actual[0], units=units, calendar=cal, decimals=NDECIMALS)} "
            f"does not identify a unique calendar-aligned {inc_val}-{display_unit} "
            f"interval. The search {exc}."
        )
        return [ctx.to_result()]
    except Exception as exc:
        ctx.add_failure(
            f"Cannot reconstruct the expected time axis using units {units!r} "
            f"and calendar {cal!r}. Technical reason: {type(exc).__name__}: {exc}"
        )
        return [ctx.to_result()]

    if bounds_available:
        rounded_bounds = _round(declared_bounds, NDECIMALS)
        rounded_theoretical_bounds = _round(theo_bounds, NDECIMALS)
        bad_bounds = np.where(
            np.any(rounded_bounds != rounded_theoretical_bounds, axis=1)
        )[0]
        if bad_bounds.size:
            index = int(bad_bounds[0])
            agreement = "does" if bad_bounds.size == 1 else "do"
            display_unit = inc_unit[:-1] if inc_unit.endswith("s") else inc_unit
            ctx.add_failure(
                f"{count_phrase(int(bad_bounds.size), 'time-bounds interval')} {agreement} not "
                f"match regular {inc_val}-{display_unit} cells. First incident at index "
                f"{index}: the file contains {format_time_interval(declared_bounds[index], units=units, calendar=cal, decimals=NDECIMALS)}. "
                f"The expected interval is {format_time_interval(theo_bounds[index], units=units, calendar=cal, decimals=NDECIMALS)}."
            )

    # Compare after rounding to NDECIMALS places. See _round docstring
    # for why this is np.round and not np.trunc.
    a_t = _round(actual, NDECIMALS)
    t_t = _round(theo, NDECIMALS)

    # For monthly instantaneous data, allow three valid timestamp conventions,
    # but require consistency across the whole file (single convention per file):
    #  - first day of each month at 00:00
    #  - 15th day of each month at 00:00
    #  - exact calendar-aware midpoint of each month interval
    allow_mon_point_midmonth = (
        instantaneous
        and (freq_id in {"mon", "monPt"})
        and (inc_unit == "months")
        and (inc_val == 1)
    )

    if allow_mon_point_midmonth:
        theo_mid = np.zeros(actual.size, dtype=float)
        theo_center = np.zeros(actual.size, dtype=float)
        cur = start_boundary
        for i in range(actual.size):
            nxt = add_time_increment(cur, inc_val, inc_unit, cal)
            mid = cftime.datetime(cur.year, cur.month, 15, 0, 0, 0, calendar=cal)
            theo_mid[i] = float(cftime.date2num(mid, units=units, calendar=cal))
            theo_center[i] = _midpoint_num(cur, nxt, units, cal)
            cur = nxt

        t_mid = _round(theo_mid, NDECIMALS)
        t_center = _round(theo_center, NDECIMALS)

        # A file passes only if the full axis matches one convention end-to-end.
        full_match_start = np.array_equal(a_t, t_t)
        full_match_mid = np.array_equal(a_t, t_mid)
        full_match_center = np.array_equal(a_t, t_center)

        if not (full_match_start or full_match_mid or full_match_center):
            # Report deviations from the closest complete convention. This also
            # gives a meaningful count for an axis that mixes valid conventions.
            differences = [
                np.where(a_t != candidate)[0] for candidate in (t_t, t_mid, t_center)
            ]
            closest = min(differences, key=lambda indices: indices.size)
            failure_count = int(closest.size)
            i = int(closest[0])
            agreement = "prevents" if failure_count == 1 else "prevent"
            ctx.add_failure(
                f"{count_phrase(failure_count, 'time value')} {agreement} the full axis "
                f"from following one permitted monthly convention. First incident at "
                f"index {i}: the file contains {format_time_value(actual[i], units=units, calendar=cal, decimals=NDECIMALS)}. "
                f"Accepted values at this index are {format_time_value(theo[i], units=units, calendar=cal, decimals=NDECIMALS)} (month-start), "
                f"{format_time_value(theo_mid[i], units=units, calendar=cal, decimals=NDECIMALS)} (day-15), or "
                f"{format_time_value(theo_center[i], units=units, calendar=cal, decimals=NDECIMALS)} (exact center). "
                f"It is {severity_word(severity)} for the full file to consistently "
                "follow one of these conventions. "
                f"(table_id={table_id}, frequency={freq_id}, var={target}, midpoint={use_midpoint})"
            )
    else:
        bad = np.where(a_t != t_t)[0]
        if bad.size:
            i = int(bad[0])
            agreement = "does" if bad.size == 1 else "do"
            annual_point_guidance = None
            if instantaneous and freq_id in {"yr", "yrPt"}:
                try:
                    decoded = cftime.num2date(
                        actual[i],
                        units=units,
                        calendar=cal,
                        only_use_cftime_datetimes=True,
                    )
                    is_annual_boundary = (
                        decoded.month,
                        decoded.day,
                        decoded.hour,
                        decoded.minute,
                        decoded.second,
                        decoded.microsecond,
                    ) == (1, 1, 0, 0, 0, 0)
                    if not is_annual_boundary:
                        annual_point_guidance = (
                            "Annual point values must be recorded at 24Z on the "
                            "last day of a year, represented as 00:00 on 1 January. "
                            "The surrounding valid annual timestamps are "
                            f"{decoded.year:04d}-01-01 00:00 and "
                            f"{decoded.year + 1:04d}-01-01 00:00; which one applies "
                            "depends on the intended reporting year and cannot be "
                            "inferred by TIME001."
                        )
                except (OverflowError, TypeError, ValueError):
                    pass

            if annual_point_guidance:
                ctx.add_failure(
                    f"{count_phrase(int(bad.size), 'time value')} {agreement} not match the expected "
                    f"axis. First incident at index {i}: "
                    f"the file contains {format_time_value(actual[i], units=units, calendar=cal, decimals=NDECIMALS)}. "
                    f"{annual_point_guidance} "
                    f"(table_id={table_id}, frequency={freq_id}, var={target}, midpoint={use_midpoint})"
                )
            else:
                ctx.add_failure(
                    f"{count_phrase(int(bad.size), 'time value')} {agreement} not match the expected "
                    f"axis. First incident at index {i}: "
                    f"the file contains {format_time_value(actual[i], units=units, calendar=cal, decimals=NDECIMALS)}. "
                    f"The expected value is {format_time_value(theo[i], units=units, calendar=cal, decimals=NDECIMALS)}. "
                    f"(table_id={table_id}, frequency={freq_id}, var={target}, midpoint={use_midpoint})"
                )

    if not ctx.messages:
        ctx.add_pass()

    return [ctx.to_result()]
