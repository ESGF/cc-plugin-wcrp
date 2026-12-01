#!/usr/bin/env python
"""Detection of CF flag variables (CF §3.5)."""

from collections.abc import Mapping


def is_flag_variable(ds, var_name):
    """Return True if ``var_name`` carries CF flag semantics
    (``flag_values`` or ``flag_meanings``), e.g. the integer region selector
    ``basin``. The default geophysical variable rules assume continuous float
    fields (float type, float ``_FillValue`` / ``missing_value`` = 1e20) and
    cannot describe the flag case.
    """
    try:
        attrs = ds.variables[var_name].ncattrs()
    except Exception:
        return False
    return "flag_values" in attrs or "flag_meanings" in attrs


def registry_declares_flags(expected_term):
    """Return True if a variable registry record declares ``flag_values`` or
    ``flag_meanings``, i.e. registers the variable as a CF flag variable."""
    if expected_term is None:
        return False
    for key in ("flag_values", "flag_meanings"):
        if isinstance(expected_term, Mapping):
            value = expected_term.get(key)
        else:
            value = getattr(expected_term, key, None)
        if value is None:
            continue
        if isinstance(value, str) and not value.strip():
            continue
        if isinstance(value, (list, tuple, set, dict)) and not value:
            continue
        return True
    return False
