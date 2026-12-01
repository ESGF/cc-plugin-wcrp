#!/usr/bin/env python
from __future__ import annotations

import re
from collections.abc import Mapping
from typing import Any, Iterable, Optional

import numpy as np
from compliance_checker.base import TestCtx
from checks.units import normalize_unit_exponents, exponent_spelling_severity, exponent_spelling_message

_UNRESTRICTED_CELL_MEASURES = {"--MODEL", "--OPT", "--UGRID"}

# ESGVOC
try:
    from esgvoc import api as voc  # type: ignore

    _ESGVOC_AVAILABLE = True
except Exception:
    voc = None
    _ESGVOC_AVAILABLE = False


# -----------------------------------------------------------------------------
# Helpers
# -----------------------------------------------------------------------------


def _to_list(value: Any) -> list[str]:
    """Convert attribute value to list of tokens."""
    if value is None:
        return []
    if isinstance(value, (list, tuple, set)):
        return [str(v).strip() for v in value if str(v).strip()]
    return [t for t in str(value).split() if t.strip()]


def _to_float(value: Any) -> Optional[float]:
    """Try converting to float (supports numpy scalar types)."""
    try:
        if hasattr(value, "item"):
            value = value.item()
        return float(value)
    except Exception:
        return None


def _ci_attr_name_lookup(obj, attribute_name: str) -> str:
    """Case-insensitive lookup of NetCDF attribute name."""
    try:
        nc_attrs = obj.ncattrs()
    except Exception:
        return attribute_name
    matches = [a for a in nc_attrs if a.lower() == attribute_name.lower()]
    return matches[0] if matches else attribute_name


def _expected_term_value(expected_term: Any, key: Optional[str]):
    """Return one expected metadata value from a normalized registry record."""
    if expected_term is None or not key:
        return None
    if isinstance(expected_term, Mapping):
        return expected_term.get(key)
    return getattr(expected_term, key, None)


def _has_expected_term_value(expected_term: Any, key: Optional[str]) -> bool:
    """Whether a branded-variable attribute has a non-empty expected value."""
    value = _expected_term_value(expected_term, key)
    if value is None:
        return False
    if isinstance(value, str):
        return bool(value.strip())
    if isinstance(value, (list, tuple, set, dict)):
        return bool(value)
    return True


def _expected_term_options(value: Any) -> list[str]:
    """Return the permitted scalar values represented by registry metadata."""
    if isinstance(value, (list, tuple, set)):
        return [str(option).strip() for option in value if str(option).strip()]
    option = str(value).strip()
    return [option] if option else []


def _ordered_items(value: Any) -> list[Any]:
    """Items of a list-valued attribute or registry value, in order.

    Strings are split into blank separated words (e.g. ``flag_meanings``),
    numeric arrays into their elements (e.g. ``flag_values``).
    """
    if isinstance(value, bytes):
        value = value.decode("utf-8", errors="replace")
    if isinstance(value, str):
        return value.split()
    if isinstance(value, (list, tuple)):
        return list(value)
    return np.atleast_1d(value).ravel().tolist()


def _ordered_items_equal(actual: Any, expected: Any) -> bool:
    """Element-wise equality in order; "0" (word) never equals 0 (number)."""
    return _ordered_items(actual) == _ordered_items(expected)


def _has_unrestricted_cell_measures(
    expected_term: Any,
    key: Optional[str],
) -> bool:
    """Whether the registry delegates ``cell_measures`` to the producer."""
    if key != "cell_measures":
        return False
    expected_options = _expected_term_options(
        _expected_term_value(expected_term, key)
    )
    return bool(_UNRESTRICTED_CELL_MEASURES.intersection(expected_options))


# -----------------------------------------------------------------------------
# MAIN
# -----------------------------------------------------------------------------


def check_attribute_suite(
    ds,
    attribute_name: str,
    severity: int,
    value_type: Optional[str] = None,
    is_required=True,  # bool OR "has_parent_experiment"/"has_sub_experiment"/... (resolved via esgvoc)
    na_value: Optional[Any] = None,
    pattern: Optional[str] = None,
    constant: Any = None,
    threshold: Any = None,
    is_above_threshold: Optional[bool] = None,
    enum: Optional[Iterable[Any]] = None,
    as_variable: Optional[bool] = None,
    is_positive: Optional[bool] = None,
    # ESGVOC vocab rule (key is OPTIONAL param of the same rule)
    cv_source_collection: Optional[str] = None,
    cv_source_collection_key: Optional[str] = None,
    project_name: Optional[str] = None,
    # Registry expected-term rule (exclusive with everything else in ATTR004)
    cv_source_term_key: Optional[str] = None,
    expected_term_comparison: str = "equal",
    report_missing_expected_term: bool = False,
    expected_term: Any = None,
    # Location
    var_name: Optional[str] = None,
    attribute_nc_name: Optional[str] = None,
    # Optional label prefix for nicer report grouping
    context: Optional[str] = None,
    unit_exponent_policy=None,
):
    """
    Attribute suite checks.

    ATTR004 rule selection (STRICT):
      Exactly ONE of the following rules can be active:
        - pattern
        - constant
        - threshold (with is_above_threshold)
        - enum
        - as_variable
        - is_positive
        - vocabulary: cv_source_collection (+ optional cv_source_collection_key)
        - registry expected-term: cv_source_term_key (+ expected_term)

      The ONLY allowed combination is:
        cv_source_collection + cv_source_collection_key

    na_value behavior:
      - if the attribute is missing -> normal ATTR001 logic
      - if the attribute exists and its value equals na_value -> stop after ATTR001
      - otherwise continue with normal validation
    """

    results = []

    # -------------------------------------------------------------------------
    # Resolve attribute source (global vs variable)
    # -------------------------------------------------------------------------
    if var_name:
        if var_name not in ds.variables:
            return []
        obj = ds.variables[var_name]
        where = f"Variable '{var_name}' attribute"
    else:
        obj = ds
        where = "Global attribute"

    # Resolve actual netCDF attribute key (case-insensitive)
    nc_key = attribute_nc_name or _ci_attr_name_lookup(obj, attribute_name)

    prefix = f"{context} " if context else ""
    label = f"{prefix}{where} '{attribute_name}'"

    unrestricted_cell_measures = _has_unrestricted_cell_measures(
        expected_term,
        cv_source_term_key,
    )

    # A main-variable attribute backed by branded-variable metadata is only
    # mandatory when that selected record actually defines an expected value.
    # When registry lookup itself failed, an issue with the same configured
    # severity is reported.
    if (
        cv_source_term_key
        and expected_term is not None
        and (
            not _has_expected_term_value(expected_term, cv_source_term_key)
            or unrestricted_cell_measures
        )
    ):
        is_required = False

    # -------------------------------------------------------------------------
    # Dynamic is_required resolution
    # -------------------------------------------------------------------------
    # is_required may be a keyword string resolved against esgvoc:
    #   "has_parent_experiment" -> required only if the CV declares a parent experiment
    #   "has_sub_experiment" -> required only if the CV declares a sub-experiment
    # A file whose experiment has no parent/sub (per the CV) makes the attribute
    # optional; a file whose experiment HAS one makes it mandatory.
    if isinstance(is_required, str):
        keyword = is_required.strip().lower()
        try:
            from checks.utils import (
                has_parent_experiment_for_ds,
                has_sub_experiment_for_ds,
                has_parent_activity_for_ds,
                has_parent_mip_era_for_ds,
            )

            if keyword == "has_parent_experiment":
                is_required = has_parent_experiment_for_ds(ds, project_name or "cmip6")
            elif keyword == "has_sub_experiment":
                is_required = has_sub_experiment_for_ds(ds, project_name or "cmip6")
            elif keyword == "has_parent_activity":
                is_required = has_parent_activity_for_ds(ds, project_name or "cmip6")
            elif keyword == "has_parent_mip_era":
                is_required = has_parent_mip_era_for_ds(ds, project_name or "cmip6")
            else:
                # Unknown keyword: fail safe -> treat as required
                is_required = True
        except Exception:
            # If esgvoc resolution fails, do not silently drop the requirement.
            is_required = True

    # -------------------------------------------------------------------------
    # ATTR001 - Existence
    # -------------------------------------------------------------------------
    existence_ctx = TestCtx(severity, f"[ATTR001] {label} existence")
    try:
        attr_value = obj.getncattr(nc_key)
    except AttributeError:
        if is_required:
            existence_ctx.add_failure(
                f"Required {where.lower()} '{attribute_name}' is missing."
            )
            results.append(existence_ctx.to_result())
        elif (
            report_missing_expected_term
            and cv_source_term_key
            and not unrestricted_cell_measures
            and _has_expected_term_value(expected_term, cv_source_term_key)
        ):
            expected_options = _expected_term_options(
                _expected_term_value(expected_term, cv_source_term_key)
            )
            registry_ctx = TestCtx(
                severity,
                f"[ATTR004] {label} registry expected-term check",
            )
            registry_ctx.add_failure(
                f"No {where.lower()} '{attribute_name}' is defined, so none of "
                f"the registered values {expected_options!r} is included."
            )
            results.append(registry_ctx.to_result())
        return results  # stop here if missing

    # -------------------------------------------------------------------------
    # Short-circuit on sentinel / not-applicable value
    # -------------------------------------------------------------------------
    # The sentinel (e.g. 'no parent', 'none') is only acceptable when the
    # attribute is NOT required. If is_required resolved to True (e.g. the CV
    # declares a parent for this experiment), a sentinel value is equivalent
    # to a missing value and must fail.
    if na_value is not None:
        if str(attr_value).strip().lower() == str(na_value).strip().lower():
            if is_required:
                existence_ctx.add_failure(
                    f"Required {where.lower()} '{attribute_name}' is set to "
                    f"'{attr_value}' but a real value is expected for this "
                    f"experiment."
                )
                results.append(existence_ctx.to_result())
            return results

    existence_ctx.add_pass()
    results.append(existence_ctx.to_result())

    # -------------------------------------------------------------------------
    # ATTR002 - Type check
    # -------------------------------------------------------------------------
    if value_type:
        type_ctx = TestCtx(severity, f"[ATTR002] {label} type")

        vt = str(value_type).lower()
        if vt in ("double", "real"):
            vt = "float"

        type_map = {
            "str": str,
            "int": (int, np.integer),
            "float": (float, np.floating),
            "double": np.float64,
            "simple": np.float32,
            "bool": (bool, np.bool_),
            "str_array": list,
        }
        expected = type_map.get(vt)

        if vt == "data":
            # CF Appendix A type "D": the attribute has the variable's type.
            var_dtype = getattr(obj, "dtype", None) if var_name else None
            attr_dtype = getattr(attr_value, "dtype", None)
            if var_dtype is None:
                type_ctx.add_failure("value_type 'data' requires a variable attribute.")
            elif attr_dtype is not None and np.dtype(attr_dtype) == np.dtype(var_dtype):
                type_ctx.add_pass()
            else:
                got = (
                    np.dtype(attr_dtype).name
                    if attr_dtype is not None
                    else type(attr_value).__name__
                )
                type_ctx.add_failure(
                    f"Type mismatch: expected the variable's type "
                    f"'{np.dtype(var_dtype).name}', got '{got}'."
                )
        elif expected is None:
            type_ctx.add_failure(f"Unsupported value_type '{value_type}'.")
        else:
            val_for_type = _to_list(attr_value) if vt == "str_array" else attr_value
            if isinstance(val_for_type, expected):
                type_ctx.add_pass()
            else:
                type_ctx.add_failure(
                    f"Type mismatch: expected {expected}, got {type(attr_value)}"
                )

        results.append(type_ctx.to_result())

    # -------------------------------------------------------------------------
    # ATTR003 - UTF-8 check
    # -------------------------------------------------------------------------
    if isinstance(attr_value, str):
        utf8_ctx = TestCtx(severity, f"[ATTR003] {label} UTF-8 encoding")
        try:
            attr_value.encode("utf-8")
            utf8_ctx.add_pass()
        except UnicodeEncodeError:
            utf8_ctx.add_failure("Non UTF-8 characters detected.")
        results.append(utf8_ctx.to_result())

    # -------------------------------------------------------------------------
    # ATTR004 - ONE exclusive rule (except vocab key parameter)
    # -------------------------------------------------------------------------

    vocab_rule_active = cv_source_collection is not None
    registry_rule_active = cv_source_term_key is not None

    rule_flags = [
        pattern is not None,
        constant is not None,
        threshold is not None,
        enum is not None,
        bool(as_variable),
        bool(is_positive),
        vocab_rule_active,
        registry_rule_active,
    ]

    # If collection_key is provided without collection => config error
    if cv_source_collection_key and not cv_source_collection:
        cfg_ctx = TestCtx(severity, f"[ATTR004] {label} rule configuration")
        cfg_ctx.add_failure(
            "cv_source_collection_key provided without cv_source_collection."
        )
        results.append(cfg_ctx.to_result())
        return results

    # Enforce strict exclusivity: only ONE rule among the 7 flags above
    if sum(rule_flags) > 1:
        cfg_ctx = TestCtx(severity, f"[ATTR004] {label} rule configuration")
        cfg_ctx.add_failure(
            "Multiple mutually exclusive ATTR004 rules defined. "
            "Allowed: exactly one of (pattern|constant|threshold|enum|as_variable|is_positive|cv_source_collection|cv_source_term_key). "
            "Note: cv_source_collection_key is only a parameter of cv_source_collection."
        )
        results.append(cfg_ctx.to_result())
        return results

    # ---------------- PATTERN ----------------
    if pattern is not None:
        ctx = TestCtx(severity, f"[ATTR004] {label} pattern check")
        try:
            if re.fullmatch(str(pattern), str(attr_value)):
                ctx.add_pass()
            else:
                ctx.add_failure(
                    f"Value '{attr_value}' does not match pattern '{pattern}'."
                )
        except re.error:
            ctx.add_failure(f"Invalid regex '{pattern}'.")
        results.append(ctx.to_result())
        return results

    # ---------------- CONSTANT ----------------
    if constant is not None:
        ctx = TestCtx(severity, f"[ATTR004] {label} constant check")
        if str(attr_value).strip() == str(constant).strip():
            ctx.add_pass()
        else:
            ctx.add_failure(f"Expected '{constant}', got '{attr_value}'.")
        results.append(ctx.to_result())
        return results

    # ---------------- THRESHOLD ----------------
    if threshold is not None:
        ctx = TestCtx(severity, f"[ATTR004] {label} threshold check")
        value = _to_float(attr_value)
        limit = _to_float(threshold)

        if is_above_threshold is None:
            ctx.add_failure("Threshold rule requires 'is_above_threshold'.")
        elif value is None:
            ctx.add_failure(f"Value '{attr_value}' is not numeric.")
        elif limit is None:
            ctx.add_failure(f"Threshold '{threshold}' is not numeric.")
        elif is_above_threshold and value >= limit:
            ctx.add_pass()
        elif not is_above_threshold and value <= limit:
            ctx.add_pass()
        else:
            operator = ">=" if is_above_threshold else "<="
            ctx.add_failure(f"Expected a value {operator} {limit}, got {value}.")

        results.append(ctx.to_result())
        return results

    # ---------------- ENUM ----------------
    if enum is not None:
        ctx = TestCtx(severity, f"[ATTR004] {label} enum check")
        allowed = [str(x) for x in enum]
        if str(attr_value) in allowed:
            ctx.add_pass()
        else:
            ctx.add_failure(f"Value '{attr_value}' not in allowed values {allowed}.")
        results.append(ctx.to_result())
        return results

    # ---------------- AS VARIABLE ----------------
    if as_variable:
        ctx = TestCtx(severity, f"[ATTR004] {label} as-variable check")
        tokens = _to_list(attr_value)
        missing = [t for t in tokens if t not in ds.variables]
        if missing:
            ctx.add_failure(f"Referenced variables not found: {missing}")
        else:
            ctx.add_pass()
        results.append(ctx.to_result())
        return results

    # ---------------- IS POSITIVE ----------------
    if is_positive:
        ctx = TestCtx(severity, f"[ATTR004] {label} positive check")
        val = _to_float(attr_value)
        if val is None:
            ctx.add_failure(f"Value '{attr_value}' is not numeric.")
        elif val > 0:
            ctx.add_pass()
        else:
            ctx.add_failure(f"Expected positive value (>0), got {val}.")
        results.append(ctx.to_result())
        return results

    # ---------------- REGISTRY expected-term ----------------
    if registry_rule_active:
        ctx = TestCtx(severity, f"[ATTR004] {label} registry expected-term check")
        if expected_term is None:
            ctx.add_failure(
                "Registry rule enabled but expected_term is None (registry not resolved)."
            )
        elif unrestricted_cell_measures:
            # These table markers delegate the choice of cell measure to the
            # data producer. The CF checker validates any supplied value.
            ctx.add_pass()
        else:
            expected_val = _expected_term_value(expected_term, cv_source_term_key)
            if expected_val is None or str(expected_val).strip() == "":
                ctx.add_failure(
                    f"{where} '{attribute_name}' is defined as {attr_value!r}, but "
                    f"the selected CV entry does not define a value for "
                    f"'{cv_source_term_key}'."
                )
            elif expected_term_comparison == "ordered_list":
                if _ordered_items_equal(attr_value, expected_val):
                    ctx.add_pass()
                else:
                    ctx.add_failure(
                        f"Expected {_ordered_items(attr_value)!r} to equal "
                        f"{_ordered_items(expected_val)!r} element by element and "
                        f"in order, from registry key '{cv_source_term_key}'."
                    )
            else:
                actual = str(attr_value).strip()
                expected_options = _expected_term_options(expected_val)
                matches = (
                    actual in expected_options
                    if expected_term_comparison == "equal"
                    else any(expected in actual for expected in expected_options)
                )
                exception_severity = exponent_spelling_severity(unit_exponent_policy)
                if not matches and attribute_name == "units" and expected_term_comparison == "equal" and exception_severity is not None:
                    equivalent = next((value for value in expected_options
                        if normalize_unit_exponents(actual) == normalize_unit_exponents(value)), None)
                    if equivalent is not None:
                        spelling = TestCtx(exception_severity, f"[ATTR004] {label} exponent spelling")
                        spelling.add_failure(exponent_spelling_message(attr_value, equivalent))
                        results.append(spelling.to_result())
                        matches = True
                if matches:
                    ctx.add_pass()
                else:
                    relation = (
                        "equal" if expected_term_comparison == "equal" else "contain"
                    )
                    expected_display = (
                        repr(expected_options[0])
                        if len(expected_options) == 1
                        else f"one of {expected_options!r}"
                    )
                    ctx.add_failure(
                        f"Expected '{attr_value}' to {relation} {expected_display} "
                        f"from registry key '{cv_source_term_key}'."
                    )
        results.append(ctx.to_result())
        return results

    # ---------------- ESGVOC vocabulary ----------------
    if vocab_rule_active:
        ctx = TestCtx(severity, f"[ATTR004] {label} vocabulary check")

        if not _ESGVOC_AVAILABLE:
            ctx.add_failure("ESGVOC library not available.")
            results.append(ctx.to_result())
            return results

        values = _to_list(attr_value) if value_type == "str_array" else [attr_value]
        invalid: list[Any] = []

        try:
            if cv_source_collection_key:
                terms = voc.get_all_terms_in_collection(
                    project_id=project_name,
                    collection_id=cv_source_collection,
                )

                if not terms:
                    ctx.add_failure(
                        f"CV collection '{cv_source_collection}' is empty or could not be retrieved."
                    )
                    results.append(ctx.to_result())
                    return results

                for val in values:
                    found = False
                    val_norm = " ".join(str(val).strip().lower().split())

                    for term in terms:
                        candidate = getattr(term, str(cv_source_collection_key), None)
                        if candidate is None:
                            continue

                        candidate_norm = " ".join(
                            str(candidate).strip().lower().split()
                        )

                        if val_norm == candidate_norm or val_norm in candidate_norm:
                            found = True
                            break

                    if not found:
                        invalid.append(val)

                if invalid:
                    ctx.add_failure(
                        f"Value(s) {invalid} not found in field '{cv_source_collection_key}' "
                        f"of any term in CV collection '{cv_source_collection}'."
                    )
                else:
                    ctx.add_pass()

                results.append(ctx.to_result())
                return results

            for val in values:
                if not voc.valid_term_in_collection(
                    value=val,
                    project_id=project_name,
                    collection_id=cv_source_collection,
                ):
                    invalid.append(val)

            if invalid:
                ctx.add_failure(
                    f"Invalid value(s) {invalid} for CV collection '{cv_source_collection}'."
                )
            else:
                ctx.add_pass()

        except Exception as e:
            ctx.add_failure(f"Vocabulary lookup error: {e}")

        results.append(ctx.to_result())
        return results

    # If no ATTR004 rule configured, we simply return existence/type/utf8 results.
    return results
