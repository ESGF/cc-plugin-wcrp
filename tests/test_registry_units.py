"""Unit-schema compatibility through the shared registry adapter."""

from types import SimpleNamespace
from pathlib import Path

import numpy as np

import pytest
from compliance_checker.base import BaseCheck
from esgvoc.api.pydantic_handler import instantiate_pydantic_term
from netCDF4 import Dataset

from checks.variable_checks.known_branded_variable import (
    normalize_known_branded_variable,
)
from plugins.cmip7 import cmip7
from plugins.wcrp_schema import WCRPConfig


UNIT_SCHEMAS = [
    pytest.param({"units": "K"}, "K", id="new-universe"),
    pytest.param({"cf_units": "K"}, "K", id="old-universe"),
    pytest.param(
        {"units": "K", "cf_units": "degC"},
        "K",
        id="prefer-units",
    ),
    pytest.param(
        {"units": None, "cf_units": "K"},
        "K",
        id="null-fallback",
    ),
    pytest.param(
        {"units": "", "cf_units": "K"},
        "K",
        id="empty-fallback",
    ),
    pytest.param({}, None, id="missing-both"),
    pytest.param(
        {"units": None, "cf_units": None},
        None,
        id="null-both",
    ),
]


@pytest.mark.parametrize(("unit_fields", "expected_units"), UNIT_SCHEMAS)
def test_registry_unit_schema_normalization(unit_fields, expected_units):
    """Normalize new, legacy, and partially populated ESGVoc subsets."""
    term = SimpleNamespace(
        id="tas_tavg-h2m-hxy-u",
        specs={"type": "known_branded_variable", **unit_fields},
    )
    subset = instantiate_pydantic_term(term, ["units", "cf_units"])

    expected = normalize_known_branded_variable(subset)

    assert expected.units == expected_units
    assert expected.cf_units == expected_units


def test_legacy_cf_units_config_reaches_attr004_through_shared_adapter(
    tmp_path,
    monkeypatch,
):
    """Keep external configurations using the old registry key functional."""
    calls = []

    def get_term(*, project_id, collection_id, term_id, **kwargs):
        calls.append(collection_id)
        assert project_id == "cmip7"
        assert collection_id == "branded_variable"
        assert term_id == "tas_tavg-h2m-hxy-u"
        return SimpleNamespace(
            id=term_id,
            units="K",
            long_name="Near-Surface Air Temperature",
        )

    monkeypatch.setattr(
        cmip7,
        "esgvoc_api",
        SimpleNamespace(get_term_in_collection=get_term),
    )
    checker = cmip7.Cmip7ProjectCheck.__new__(cmip7.Cmip7ProjectCheck)
    checker._expected_term_cache = None
    checker._geo_var_cache = "tas"
    checker.project_name = "cmip7"
    checker.config = WCRPConfig.model_validate(
        {
            "project_name": "cmip7",
            "project_version": "test",
            "variable": {
                "attributes": {
                    "units": {
                        "value_type": "str",
                        "cv_source_term_key": "cf_units",
                    }
                }
            },
        }
    )

    with Dataset(tmp_path / "tas.nc", "w") as ds:
        ds.variable_id = "tas"
        ds.branded_variable = "tas_tavg-h2m-hxy-u"
        variable = ds.createVariable("tas", "f4")
        variable.units = "K"

        matching = checker.check_Geophysical_Variable(ds)
        matching_attr004 = [r for r in matching if "[ATTR004]" in r.name]
        assert len(matching_attr004) == 1
        assert matching_attr004[0].value[0] == matching_attr004[0].value[1]
        assert checker._expected_term_cache.cf_units == "K"

        variable.units = "wrong-unit"
        mismatching = checker.check_Geophysical_Variable(ds)
        mismatching_attr004 = [r for r in mismatching if "[ATTR004]" in r.name]
        assert len(mismatching_attr004) == 1
        assert mismatching_attr004[0].value[0] < mismatching_attr004[0].value[1]

    assert calls == ["branded_variable"]


# Registry records as returned for CMIP7 known branded variables.
_BASIN_RECORD = SimpleNamespace(
    flag_values=[0, 1, 2],
    flag_meanings=["global_land", "southern_ocean", "atlantic_ocean"],
)
_NON_FLAG_RECORD = SimpleNamespace(flag_values=None, flag_meanings=None)


def _write_main_variable(path, name, dtype, *, fill, missing_dtype=None, flags=True):
    """Write a main data variable, optionally with CF flag attributes."""
    ds = Dataset(path, "w")
    ds.createDimension("i", 3)
    variable = ds.createVariable(name, dtype, ("i",), fill_value=fill)
    if flags:
        variable.flag_values = np.array([0, 1, 2], dtype=dtype)
        variable.flag_meanings = "global_land southern_ocean atlantic_ocean"
    if missing_dtype is not None:
        # setncattr keeps the given type; attribute assignment would cast
        # missing_value to the variable type.
        variable.setncattr("missing_value", np.array(fill, dtype=missing_dtype))
    return ds


def _failures(results):
    return [r.name for r in results if r.value[0] < r.value[1]]


def _assert_failures(results, expected_failures):
    failures = _failures(results)
    assert len(failures) == len(expected_failures), failures
    for expected in expected_failures:
        assert any(expected in name for name in failures), (expected, failures)


_UNREGISTERED_FLAG_FAILURES = [
    "flag_values' registry",
    "flag_meanings' registry",
]

_FLOAT_RULE_FAILURES = [
    "Variable Type Check",
    "_FillValue' type",
    "_FillValue' constant",
    "missing_value' type",
    "missing_value' constant",
]


@pytest.mark.parametrize(
    "dtype, missing_dtype, fill, expected_failures",
    [
        ("i4", "i4", -999, []),
        ("i8", "i8", -999, []),
        ("i2", "i2", -999, []),
        ("i4", "i4", -127, ["_FillValue' constant", "missing_value' constant"]),
        ("i4", None, None, ["_FillValue' existence", "missing_value' existence"]),
        ("i8", "i4", -999, ["missing_value' type"]),
        ("i2", "i4", -999, ["missing_value' type"]),
        ("i4", "f8", -999, ["missing_value' type", "missing_value' constant"]),
        (
            "f4",
            "f4",
            -999,
            ["Variable Type Check", "_FillValue' constant", "missing_value' constant"],
        ),
    ],
    ids=[
        "int32",
        "int64",
        "int16",
        "other_value",
        "missing",
        "missing_value_type_differs",
        "int16_with_int32_missing_value",
        "float_missing_value",
        "float_flag_variable",
    ],
)
def test_cmip7_flag_variable_uses_integer_flag_rules(
    tmp_path, dtype, missing_dtype, fill, expected_failures
):
    """Registered flag variables get the integer flag rules."""
    checker = _cmip7_checker_with_shipped_fill_rules("basin", _BASIN_RECORD)

    with _write_main_variable(
        tmp_path / "basin.nc", "basin", dtype, fill=fill, missing_dtype=missing_dtype
    ) as ds:
        results = checker.check_Geophysical_Variable(ds)

    _assert_failures(results, expected_failures)


@pytest.mark.parametrize(
    "dtype, fill",
    [("i1", -1), ("u2", 65535), ("u4", 4294967295), ("u8", 2**64 - 1)],
    ids=["int8", "uint16", "uint32", "uint64"],
)
def test_cmip7_flag_variable_rejects_types_without_cmor_fill_value(
    tmp_path, dtype, fill
):
    """Only int16, int32 and int64 can store the required fill value -999."""
    checker = _cmip7_checker_with_shipped_fill_rules("basin", _BASIN_RECORD)

    with _write_main_variable(
        tmp_path / "basin.nc", "basin", dtype, fill=fill, missing_dtype=dtype
    ) as ds:
        results = checker.check_Geophysical_Variable(ds)

    _assert_failures(
        results,
        ["Variable Type Check", "_FillValue' constant", "missing_value' constant"],
    )


@pytest.mark.parametrize("dtype", ["u2", "u4"], ids=["uint16", "uint32"])
def test_cmip7_unsigned_flag_variable_fails_even_if_explicitly_enabled(
    tmp_path, dtype
):
    """Allowing unsigned storage in flag_type cannot make -999 storable."""
    checker = _cmip7_checker_with_shipped_fill_rules("basin", _BASIN_RECORD)
    checker.config.variable.flag_type.data_type = ["int16", "int32", "int64", "u"]
    fill = np.iinfo(dtype).max

    with _write_main_variable(
        tmp_path / "basin.nc", "basin", dtype, fill=fill, missing_dtype=dtype
    ) as ds:
        results = checker.check_Geophysical_Variable(ds)

    _assert_failures(results, ["_FillValue' constant", "missing_value' constant"])


def test_cmip7_registered_flag_variable_without_flag_attributes_uses_flag_rules(
    tmp_path,
):
    """The registry, not the file, decides that basin is a flag variable: the
    integer fill rules pass and the missing flag attributes are reported."""
    checker = _cmip7_checker_with_shipped_fill_rules("basin", _BASIN_RECORD)

    with _write_main_variable(
        tmp_path / "basin.nc", "basin", "i4", fill=-999, missing_dtype="i4", flags=False
    ) as ds:
        results = checker.check_Geophysical_Variable(ds)

    _assert_failures(results, ["flag_values' existence", "flag_meanings' existence"])
    for result in results:
        if "existence" in result.name and result.value[0] < result.value[1]:
            assert result.weight == BaseCheck.HIGH


def test_cmip7_non_flag_registry_entry_with_added_flag_attributes_keeps_float_rules(
    tmp_path,
):
    """Adding flag attributes to a non-flag variable does not select flag rules."""
    checker = _cmip7_checker_with_shipped_fill_rules("tas", _NON_FLAG_RECORD)

    with _write_main_variable(
        tmp_path / "tas.nc", "tas", "i4", fill=-999, missing_dtype="i4"
    ) as ds:
        results = checker.check_Geophysical_Variable(ds)

    _assert_failures(results, [*_FLOAT_RULE_FAILURES, *_UNREGISTERED_FLAG_FAILURES])


def test_cmip7_flag_attributes_on_variable_without_registered_flags(tmp_path):
    """A float variable defining flag attributes its registry entry lacks."""
    checker = _cmip7_checker_with_shipped_fill_rules("tas", _NON_FLAG_RECORD)

    with _write_main_variable(
        tmp_path / "tas.nc", "tas", "f4", fill=np.float32(1.0e20), missing_dtype="f4"
    ) as ds:
        results = checker.check_Geophysical_Variable(ds)

    _assert_failures(results, _UNREGISTERED_FLAG_FAILURES)
    messages = [m for r in results for m in r.msgs]
    assert any(
        "the selected CV entry does not define a value for 'flag_values'" in m
        for m in messages
    )


def test_cmip7_non_flag_variable_without_flag_attributes_has_no_flag_findings(
    tmp_path,
):
    checker = _cmip7_checker_with_shipped_fill_rules("tas", _NON_FLAG_RECORD)

    with _write_main_variable(
        tmp_path / "tas.nc",
        "tas",
        "f4",
        fill=np.float32(1.0e20),
        missing_dtype="f4",
        flags=False,
    ) as ds:
        results = checker.check_Geophysical_Variable(ds)

    _assert_failures(results, [])
    assert not any("flag_" in r.name for r in results)


def _set_attribute(variable, name, value):
    variable.setncattr(name, value)


def _swap(values):
    values = list(values)
    values[0], values[1] = values[1], values[0]
    return values


@pytest.mark.parametrize(
    "attribute, value, expected_failures",
    [
        # wrong type
        ("flag_values", np.array([0, 1, 2], dtype="i8"), ["flag_values' type"]),
        ("flag_values", np.array([0, 1, 2], dtype="f8"), ["flag_values' type"]),
        (
            "flag_meanings",
            np.array([0, 1, 2], dtype="i4"),
            ["flag_meanings' type", "flag_meanings' registry"],
        ),
        # wrong value
        ("flag_values", np.array([0, 1, 3], dtype="i4"), ["flag_values' registry"]),
        ("flag_values", np.array(_swap([0, 1, 2]), dtype="i4"), ["flag_values' registry"]),
        ("flag_values", np.array([0, 1], dtype="i4"), ["flag_values' registry"]),
        (
            "flag_meanings",
            "global_land southern_ocean pacific_ocean",
            ["flag_meanings' registry"],
        ),
        (
            "flag_meanings",
            " ".join(_swap(["global_land", "southern_ocean", "atlantic_ocean"])),
            ["flag_meanings' registry"],
        ),
        (
            "flag_meanings",
            "global_land southern_ocean",
            ["flag_meanings' registry"],
        ),
        # same words with other blank separation are equal
        ("flag_meanings", "  global_land  southern_ocean atlantic_ocean ", []),
    ],
    ids=[
        "values_int64_on_int32_variable",
        "values_float",
        "meanings_numeric",
        "values_other_value",
        "values_other_order",
        "values_too_few",
        "meanings_other_value",
        "meanings_other_order",
        "meanings_too_few",
        "meanings_extra_blanks",
    ],
)
def test_cmip7_registered_flag_attributes_type_and_value(
    tmp_path, attribute, value, expected_failures
):
    checker = _cmip7_checker_with_shipped_fill_rules("basin", _BASIN_RECORD)

    with _write_main_variable(
        tmp_path / "basin.nc", "basin", "i4", fill=-999, missing_dtype="i4"
    ) as ds:
        _set_attribute(ds.variables["basin"], attribute, value)
        results = checker.check_Geophysical_Variable(ds)

    _assert_failures(results, expected_failures)


@pytest.mark.parametrize("missing", ["flag_values", "flag_meanings"])
def test_cmip7_registered_flag_attribute_missing(tmp_path, missing):
    checker = _cmip7_checker_with_shipped_fill_rules("basin", _BASIN_RECORD)

    with _write_main_variable(
        tmp_path / "basin.nc", "basin", "i4", fill=-999, missing_dtype="i4"
    ) as ds:
        ds.variables["basin"].delncattr(missing)
        results = checker.check_Geophysical_Variable(ds)

    _assert_failures(results, [f"{missing}' existence"])


def test_cmip7_non_flag_variable_keeps_float_fill_value_rules(tmp_path):
    checker = _cmip7_checker_with_shipped_fill_rules("tas", _NON_FLAG_RECORD)

    with Dataset(tmp_path / "tas.nc", "w") as ds:
        variable = ds.createVariable("tas", "f4", (), fill_value=np.float32(-999))
        variable.missing_value = np.float32(-999)
        results = checker.check_Geophysical_Variable(ds)

    _assert_failures(results, ["_FillValue' constant", "missing_value' constant"])


def test_cmip7_flag_rules_fall_back_to_file_without_registry_record(tmp_path):
    """Without a registry record, the file's flag attributes decide."""
    checker = _cmip7_checker_with_shipped_fill_rules("basin", None)
    checker._get_expected_from_registry = lambda *_args: (None, [])

    with _write_main_variable(
        tmp_path / "basin.nc", "basin", "i4", fill=-999, missing_dtype="i4"
    ) as ds:
        results = checker.check_Geophysical_Variable(ds)

    _assert_failures(results, [])


def _cmip7_checker_with_shipped_fill_rules(variable_name, expected_term):
    """A CMIP7 checker with the shipped type, fill and missing value rules."""
    import toml

    path = Path(cmip7.__file__).parent / "config" / "wcrp" / "geophysical_variable.toml"
    variable = toml.load(path)["variable"]
    keys = ("fill_value", "missing_value")
    attribute_keys = (*keys, "flag_values", "flag_meanings")
    checker = cmip7.Cmip7ProjectCheck.__new__(cmip7.Cmip7ProjectCheck)
    checker._expected_term_cache = expected_term
    checker._geo_var_cache = variable_name
    checker.project_name = "cmip7"
    checker.config = WCRPConfig.model_validate(
        {
            "project_name": "cmip7",
            "project_version": "test",
            "variable": {
                "type": variable["type"],
                "flag_type": variable["flag_type"],
                "attributes": {key: variable["attributes"][key] for key in attribute_keys},
                "flag_attributes": {key: variable["flag_attributes"][key] for key in keys},
            },
        }
    )
    return checker


def test_cmip7_fill_values_in_flag_data_are_not_flag_values(tmp_path):
    """Fill values in the data array are described by _FillValue and
    missing_value only, not by the flag attributes."""
    checker = _cmip7_checker_with_shipped_fill_rules("basin", _BASIN_RECORD)

    with _write_main_variable(
        tmp_path / "basin.nc", "basin", "i4", fill=-999, missing_dtype="i4"
    ) as ds:
        ds.variables["basin"][:] = np.ma.masked_equal([0, -999, 2], -999)
        assert -999 not in ds.variables["basin"].flag_values
        results = checker.check_Geophysical_Variable(ds)

    _assert_failures(results, [])
