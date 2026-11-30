from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from compliance_checker.base import BaseCheck
from esgvoc.apps.ncattvalid import GAReport
from netCDF4 import Dataset

from checks.attribute_checks.check_attribute_suite import check_attribute_suite
from checks.coordinate_checks.esgvoc import (
    CoordinateMetadataError,
    load_catalog,
    load_grid_metadata,
    require_supported_version,
)
from checks.coordinate_checks.grid import (
    _reduced_grid_guidance,
    _horizontal_label_for_grid_guidance,
    check_grid_cell_count,
    check_grid_label_recommendation,
    check_grid_mapping_consistency,
    check_grid_region_consistency,
)
from checks.coordinate_checks.model import Catalog
from checks.coordinate_checks.suite import check_coordinate_catalog
from checks.coordinate_checks.topology import (
    GridTopologyConfig,
    load_grid_topology_config,
    resolve_grid_topology,
)
from checks.coordinate_checks.utils import expected_formula_terms
from checks.coordinate_checks.validation import (
    Findings,
    check_direct_vertical_values,
    check_missing_value_attributes,
    check_single_longitude_cycle,
)
from checks.time_checks.check_time_calendar import check_calendar_recommendation
from plugins.cmip7.cmip7 import Cmip7ProjectCheck
from plugins.wcrp_schema import (
    CoordinateMissingValueAttributesRule,
    CoordinateNominalResolutionRule,
)


FAMILIES = {
    "identity": BaseCheck.HIGH,
    "dimension_order": BaseCheck.HIGH,
    "attributes": BaseCheck.HIGH,
    "missing_value_attributes": BaseCheck.MEDIUM,
    "missing_value_integrity": BaseCheck.HIGH,
    "missing_value_prohibited": BaseCheck.HIGH,
    "recommendations": BaseCheck.MEDIUM,
    "direction": BaseCheck.HIGH,
    "valid_range": BaseCheck.HIGH,
    "grid_geometry_missing_values": BaseCheck.HIGH,
    "grid_latitude_valid_range": BaseCheck.HIGH,
    "grid_longitude_valid_range": BaseCheck.HIGH,
    "grid_longitude_single_cycle": BaseCheck.HIGH,
    "requested_values": BaseCheck.HIGH,
    "bounds": BaseCheck.HIGH,
    "bounds_name": BaseCheck.MEDIUM,
    "associations": BaseCheck.HIGH,
    "grid": BaseCheck.HIGH,
    "formula": BaseCheck.HIGH,
}
FAMILIES_WITH_INFORMATION = {
    **FAMILIES,
    "allowed_when_unset": BaseCheck.LOW,
}
CMIP7_NAMING_FAMILIES = {
    **FAMILIES,
    "bounds_name": BaseCheck.HIGH,
    "bounds_name_recommendations": BaseCheck.MEDIUM,
}


@pytest.fixture
def nc(tmp_path):
    dataset = Dataset(tmp_path / "coordinate.nc", "w")
    yield dataset
    dataset.close()


def messages(results):
    return [message for result in results for message in result.msgs]


def missing_value_policy(*, required=False):
    return CoordinateMissingValueAttributesRule(
        severity="M",
        integrity_severity="H",
        prohibited_severity="H",
        required_for_auxiliary=required,
        expected_values_by_data_type={"real": 1.0e20, "double": 1.0e20},
    )


def assert_coordinate_families_pass(results, *codes):
    for result in results:
        if any(f"[{code}]" in result.name for code in codes):
            assert not result.msgs, (result.name, result.msgs)


def catalog(coordinates, *, dimensions=None, **collections):
    dimensions = dimensions or list(coordinates)
    return Catalog(
        project_id="cmip7",
        branded_variable_id="ta_ti-u-hxy-air",
        branded_variable={"id": "ta_ti-u-hxy-air", "out_name": "ta"},
        coordinate_ids=tuple(dimensions),
        data_coordinates=coordinates,
        model_levels=collections.get("model_levels", {}),
        formula_terms=collections.get("formula_terms", {}),
        grid_variables=collections.get("grid_variables", {}),
        grid_axes=collections.get("grid_axes", {}),
    )


def coordinate(identifier, kind, out_name, **values):
    return {
        "id": identifier,
        "coordinate_type": kind,
        "data_type": values.pop("data_type", "double"),
        "out_name": out_name,
        "bounds_required": values.pop("bounds_required", False),
        **values,
    }


@pytest.mark.parametrize(
    ("root", "expected"),
    [
        ("baresoilFrac", "baresoilFrac"),
        (
            {"id": "baresoilfrac", "drs_name": "baresoilFrac"},
            "baresoilFrac",
        ),
        ({"id": "baresoilfrac"}, "baresoilfrac"),
    ],
)
def test_catalog_resolves_variable_root_name_fallback(root, expected):
    result = Catalog(
        project_id="cmip7",
        branded_variable_id="baresoilfrac_tavg-u-hxy-u",
        branded_variable={"variable_root_name": root},
        coordinate_ids=(),
    )

    assert result.data_variable_name == expected


def test_esgvoc_version_is_at_least_7_1_0():
    with pytest.raises(CoordinateMetadataError, match=r"esgvoc>=7\.1\.0"):
        require_supported_version("7.1.0.dev1")
    assert require_supported_version("7.1.0") == "7.1.0"


def test_catalog_reads_each_coordinate_collection_once():
    class API:
        def __init__(self):
            self.calls = []

        def get_term_in_collection(self, project, descriptor, identifier, fields):
            assert project == "cmip7"
            assert descriptor == "branded_variable"
            assert "cell_methods" in fields
            assert "compound_name" in fields
            assert "horizontal_label" in fields
            self.calls.append(("one", descriptor))
            return {
                "id": identifier,
                "out_name": "ta",
                "dimensions": ["time1"],
                "cell_methods": ["area: time: mean", "area: mean time: mean"],
                "compound_name": ["atmos.ta.ti-u-hxy-air.mon.glb"],
                "horizontal_label": {"id": "hxy"},
            }

        def get_all_terms_in_collection(self, project, descriptor, fields):
            self.calls.append(("all", descriptor))
            if descriptor == "data_coordinate":
                return [coordinate("time1", "standard_1d", "time")]
            return [{"id": f"test_{descriptor}"}]

    api = API()
    result = load_catalog("ta_ti-u-hxy-air", api=api, installed_version="7.1.0")
    assert result.coordinate_ids == ("time1",)
    assert result.branded_variable["cell_methods"] == [
        "area: time: mean",
        "area: mean time: mean",
    ]
    assert result.branded_variable["compound_name"] == [
        "atmos.ta.ti-u-hxy-air.mon.glb"
    ]
    assert result.branded_variable["horizontal_label"] == {"id": "hxy"}
    assert api.calls.count(("one", "branded_variable")) == 1
    assert api.calls.count(("all", "data_coordinate")) == 1
    assert [call for call in api.calls if call[0] == "all"] == [
        ("all", "data_coordinate"),
        ("all", "model_level_coordinate"),
        ("all", "formula_term"),
        ("all", "grid_variable"),
        ("all", "grid_axis"),
    ]


def test_catalog_normalizes_mixed_case_branded_variable_id():
    class API:
        requested_id = None

        def get_term_in_collection(self, project, descriptor, identifier, fields):
            assert project == "cmip7"
            assert descriptor == "branded_variable"
            self.requested_id = identifier
            return {
                "id": "baresoilfrac_tavg-u-hxy-u",
                "out_name": "baresoilFrac",
                "dimensions": ["time1"],
            }

        def get_all_terms_in_collection(self, project, descriptor, fields):
            if descriptor == "data_coordinate":
                return [coordinate("time1", "standard_1d", "time")]
            return [{"id": f"test_{descriptor}"}]

    api = API()
    result = load_catalog(
        "baresoilFrac_tavg-u-hxy-u",
        api=api,
        installed_version="7.1.0",
    )

    assert api.requested_id == "baresoilfrac_tavg-u-hxy-u"
    assert result.branded_variable_id == "baresoilfrac_tavg-u-hxy-u"
    assert result.data_variable_name == "baresoilFrac"


def test_grid_metadata_is_read_once_with_topology_and_cell_count():
    class API:
        def __init__(self):
            self.calls = []

        def get_term_in_data_descriptor(self, descriptor, identifier, fields):
            self.calls.append((descriptor, identifier, tuple(fields)))
            return {
                "id": identifier,
                "grid_type": {"id": "tripolar"},
                "grid_mapping": {"id": "latitude_longitude"},
                "n_cells": 118800,
            }

    api = API()
    metadata = load_grid_metadata(
        "g126", api=api, installed_version="7.1.0"
    )

    assert metadata["grid_type"] == {"id": "tripolar"}
    assert metadata["grid_mapping"] == {"id": "latitude_longitude"}
    assert metadata["n_cells"] == 118800
    assert "region" in api.calls[0][2]
    assert len(api.calls) == 1
    assert api.calls[0][:2] == ("grid", "g126")


def test_grid_metadata_loading_error_names_the_registered_grid():
    class API:
        def get_term_in_data_descriptor(self, descriptor, identifier, fields):
            raise RuntimeError("database is locked")

    with pytest.raises(
        CoordinateMetadataError,
        match="ESGVoc failed while reading registered grid 'g126'.*database is locked",
    ):
        load_grid_metadata("g126", api=API(), installed_version="7.1.0")


def test_setup_failure_is_one_verbose_high_result(nc, monkeypatch):
    nc.branded_variable = "ta_ti-u-hxy-air"
    calls = []

    def fail(*args, **kwargs):
        calls.append(1)
        raise CoordinateMetadataError(
            "ESGVoc could not read CMIP7 'grid_axis' coordinate metadata: "
            "DatabaseError: database is locked"
        )

    monkeypatch.setattr("plugins.cmip7.cmip7.load_catalog", fail)
    checker = Cmip7ProjectCheck()
    checker.setup(nc)
    setup_results = checker.check_Coordinate_Metadata_Setup(nc)
    assert len(calls) == 1
    assert len(setup_results) == 1
    assert setup_results[0].weight == BaseCheck.HIGH
    assert "database is locked" in setup_results[0].msgs[0]
    assert checker.check_Coordinate_Standard(nc) == []


def test_time001_is_skipped_when_branded_variable_catalogue_is_unavailable(nc):
    nc.frequency = "monC"
    nc.table_id = "Amon"
    nc.variable_id = "tas"
    nc.createDimension("time", 3)
    nc.createDimension("bnds", 2)
    time = nc.createVariable("time", "f8", ("time",))
    time.units = "days since 2000-01-01"
    time.calendar = "standard"
    time.climatology = "climatology_bnds"
    time[:] = [15.0, 44.0, 74.0]
    nc.createVariable("climatology_bnds", "f8", ("time", "bnds"))[:] = [
        [0.0, 30.0],
        [30.0, 60.0],
        [60.0, 90.0],
    ]
    nc.createVariable("tas", "f4", ("time",))

    checker = Cmip7ProjectCheck()
    checker._load_split_config()
    checker._coordinate_catalog = None
    checker._coordinate_setup_error = "coordinate catalogue unavailable"

    results = checker.check_Coordinates(nc)

    assert not any("TIME001" in result.name for result in results)


@pytest.mark.parametrize("is_climatology", [False, True])
def test_time003_uses_esgvoc_coordinate_climatology(
    nc, monkeypatch, is_climatology
):
    nc.frequency = "mon"
    nc.createDimension("time", 1)
    time = nc.createVariable("time", "f8", ("time",))
    time.units = "days since 2000-01-01"
    time.calendar = "standard"
    time[:] = [0.0]
    nc.createVariable("ta", "f4", ("time",))
    entry = coordinate(
        "time_climatology" if is_climatology else "time",
        "standard_1d",
        "time",
        axis="T",
        cf_standard_name="time",
        units="days since ?",
        is_climatology=is_climatology,
    )
    checker = Cmip7ProjectCheck()
    checker._load_split_config()
    checker._coordinate_catalog = catalog({entry["id"]: entry})
    observed = {}

    def capture(*args, **kwargs):
        observed.update(kwargs)
        return []

    monkeypatch.setattr("plugins.cmip7.cmip7.check_time_squareness", lambda *a, **k: [])
    monkeypatch.setattr(
        "plugins.cmip7.cmip7.check_time_range_vs_filename", capture
    )

    checker.check_Coordinates(nc)

    assert observed["expected_is_climatology"] is is_climatology
    assert observed["report_climatology_mismatch"] is False


def test_time003_reports_climatology_mismatch_when_coord008_is_disabled(
    nc, monkeypatch
):
    nc.frequency = "mon"
    nc.createDimension("time", 1)
    time = nc.createVariable("time", "f8", ("time",))
    time.units = "days since 2000-01-01"
    time.calendar = "standard"
    time[:] = [0.0]
    nc.createVariable("ta", "f4", ("time",))
    entry = coordinate(
        "time_climatology",
        "standard_1d",
        "time",
        axis="T",
        cf_standard_name="time",
        units="days since ?",
        is_climatology=True,
    )
    checker = Cmip7ProjectCheck()
    checker._load_split_config()
    checker.config.coordinates.registry.bounds = None
    checker._coordinate_catalog = catalog({entry["id"]: entry})
    observed = {}

    monkeypatch.setattr("plugins.cmip7.cmip7.check_time_squareness", lambda *a, **k: [])

    def capture(*args, **kwargs):
        observed.update(kwargs)
        return []

    monkeypatch.setattr(
        "plugins.cmip7.cmip7.check_time_range_vs_filename", capture
    )

    checker.check_Coordinates(nc)

    assert observed["report_climatology_mismatch"] is True


def test_calendar_message_wording_follows_configured_severity(nc):
    nc.createDimension("time", 1)
    time = nc.createVariable("time", "f8", ("time",))
    time.units = "days since 2000-01-01"
    time.calendar = "standard"

    result = check_calendar_recommendation(nc, severity=BaseCheck.HIGH)

    assert any(
        "It is required to use 'proleptic_gregorian'" in msg for msg in messages(result)
    )


def test_coordinate_calendar_enum_does_not_add_preference_advisory(nc):
    nc.createDimension("time", 1)
    time = nc.createVariable("time", "f8", ("time",))
    time.calendar = "gregorian"

    result = check_attribute_suite(
        nc,
        attribute_name="calendar",
        severity=BaseCheck.LOW,
        is_required=False,
        enum=["gregorian"],
        var_name="time",
        context="Coordinate",
    )

    assert messages(result) == []


def test_calendar_recommendation_uses_configured_values(nc):
    nc.createDimension("time", 1)
    time = nc.createVariable("time", "f8", ("time",))
    time.units = "days since 2000-01-01"
    time.calendar = "gregorian"

    result = check_calendar_recommendation(
        nc,
        severity=BaseCheck.MEDIUM,
        discouraged_values=["standard", "gregorian"],
        preferred_value="proleptic_gregorian",
    )

    assert any(
        "value 'gregorian'. It is recommended to use "
        "'proleptic_gregorian' instead." in msg
        for msg in messages(result)
    )


def test_calendar_recommendation_ignores_values_owned_by_attr004(nc):
    nc.createDimension("time", 1)
    time = nc.createVariable("time", "f8", ("time",))
    time.units = "days since 2000-01-01"
    time.calendar = "gregorian"

    result = check_calendar_recommendation(
        nc,
        severity=BaseCheck.MEDIUM,
        discouraged_values=["standard"],
    )

    assert messages(result) == []


def test_grid_topology_mapping_prefers_label_over_general_emd_rules():
    config = GridTopologyConfig(
        grid_labels={"g123": "rectilinear"},
        grid_types={"tripolar": "curvilinear"},
        grid_type_and_mapping={("tripolar", "special_projection"): "unstructured"},
    )
    assert resolve_grid_topology(config, grid_label="g123") == (
        "rectilinear",
        None,
    )
    assert resolve_grid_topology(
        config,
        grid_label="g123",
        grid_type={"id": "tripolar"},
        grid_mapping={"id": "special_projection"},
    ) == ("rectilinear", None)
    assert resolve_grid_topology(
        config,
        grid_label="new_grid",
        grid_type={"id": "tripolar"},
        grid_mapping={"id": "special_projection"},
    ) == ("unstructured", None)
    assert resolve_grid_topology(
        config, grid_label="g123", grid_type="not_yet_mapped"
    ) == ("rectilinear", None)


def test_default_grid_topology_mapping_is_loaded_from_toml():
    config_path = Path(__file__).parents[1] / (
        "plugins/cmip7/config/wcrp/mappings/grid_topology.toml"
    )
    config = load_grid_topology_config(config_path)
    assert resolve_grid_topology(config, grid_label="g100") == (
        "rectilinear",
        None,
    )
    assert resolve_grid_topology(config, grid_label="g117") == (
        "unstructured",
        None,
    )
    assert resolve_grid_topology(config, grid_label="g102") == (
        "curvilinear",
        None,
    )
    assert resolve_grid_topology(
        config,
        grid_label="g229",
        grid_type="regular_latitude_longitude",
        grid_mapping="polar_stereographic",
    ) == ("curvilinear", None)
    assert config.grid_type_and_mapping == {
        ("stretched", "latitude_longitude"): "rectilinear"
    }
    assert config.allow_standard_name_fallback is True
    assert config.recommended_grid_labels_by_horizontal_label == {}
    assert config.recommended_grid_labels_by_horizontal_label_and_region == {
        ("hm", "glb"): "g010",
        ("hm", "nh"): "g011",
        ("hm", "sh"): "g012",
        ("hs", "glb"): "g013",
        ("ht", "glb"): "g014",
        ("hm", "30S-90S"): "g015",
        ("hm", "grl"): "g016",
        ("hm", "ata"): "g017",
    }
    assert config.accepted_grid_labels_by_horizontal_label_and_region == {}
    assert config.recommended_grid_types_by_horizontal_label == {
        "hy": "regular_latitude_longitude",
        "hyb": "basin_by_latitude"
    }
    assert config.reduced_horizontal_labels == frozenset(
        {"hm", "hy", "hyb", "hys"}
    )


def test_manual_grid_labels_agree_with_universe_grid_metadata_snapshot():
    root = Path(__file__).parents[1]
    config = load_grid_topology_config(
        root / "plugins/cmip7/config/wcrp/mappings/grid_topology.toml"
    )
    # Generated from the ESGVoc Universe grid descriptor, independently of the
    # compatibility grid-label groups in the TOML file.
    grouped_metadata = json.loads(
        (root / "tests/data/cmip7_grid_topology_metadata.json").read_text(
            encoding="utf-8"
        )
    )
    metadata = {}
    for pair, labels in grouped_metadata.items():
        grid_type, grid_mapping = pair.split("|", 1)
        for label in labels:
            assert label not in metadata, f"Duplicate grid metadata for {label}"
            metadata[label] = (grid_type, grid_mapping)

    missing = sorted(set(config.grid_labels) - set(metadata))
    assert missing == [], f"Manual grid labels missing from Universe metadata: {missing}"
    intentional_overrides = {
        "g229": (
            "regular_latitude_longitude",
            "polar_stereographic",
            "curvilinear",
        )
    }
    mismatches = []
    for label, expected in sorted(config.grid_labels.items()):
        grid_type, grid_mapping = metadata[label]
        if label in intentional_overrides:
            expected_type, expected_mapping, expected_topology = (
                intentional_overrides[label]
            )
            assert (grid_type, grid_mapping, expected) == (
                expected_type,
                expected_mapping,
                expected_topology,
            )
            assert resolve_grid_topology(
                config,
                grid_label=label,
                grid_type=grid_type,
                grid_mapping=grid_mapping,
            ) == (expected_topology, None)
            continue
        actual, error = resolve_grid_topology(
            config,
            grid_type=grid_type,
            grid_mapping=grid_mapping,
        )
        if error or actual != expected:
            mismatches.append(
                (label, expected, actual, grid_type, grid_mapping, error)
            )
    assert mismatches == []


def test_grid_topology_mapping_can_disable_standard_name_fallback(tmp_path):
    config_path = tmp_path / "grid_topology.toml"
    config_path.write_text(
        "[coordinate_identification]\n"
        "allow_standard_name_fallback = false\n",
        encoding="utf-8",
    )

    config = load_grid_topology_config(config_path)

    assert config.allow_standard_name_fallback is False


def test_cmip7_config_separates_required_and_recommended_bounds_names():
    checker = Cmip7ProjectCheck()
    checker._load_split_config()
    naming = checker.config.coordinates.registry.bounds_name
    recommendations = (
        checker.config.coordinates.registry.bounds_name_recommendations
    )
    assert naming.severity == "H"
    assert recommendations.severity == "M"
    assert naming.bounds_dimension_name == "bnds"
    assert naming.vertices_dimension_name == "vertices"
    assert naming.climatology_bounds_name == "climatology_bnds"


def test_cmip7_config_enables_optional_physical_direction_checks():
    checker = Cmip7ProjectCheck()
    checker._load_split_config()
    direction = checker.config.coordinates.registry.direction
    assert direction.check_direct_physical_values is True
    assert direction.check_formula_derived_profile is True


def test_cmip7_config_sets_registered_grid_cell_count_severities():
    checker = Cmip7ProjectCheck()
    checker._load_split_config()
    registry = checker.config.coordinates.registry

    assert registry.grid_label_recommendation.severity == "M"
    assert registry.grid_cell_count_availability.severity == "L"
    assert registry.grid_cell_count_consistency.severity == "M"
    assert registry.grid_mapping_consistency.severity == "M"
    assert registry.grid_region_consistency.severity == "M"
    assert registry.grid_geometry_missing_values.severity == "H"


def test_cmip7_config_sets_optional_auxiliary_missing_value_policy():
    checker = Cmip7ProjectCheck()
    checker._load_split_config()
    rule = checker.config.coordinates.registry.missing_value_attributes

    assert rule.severity == "M"
    assert rule.integrity_severity == "H"
    assert rule.prohibited_severity == "H"
    assert rule.required_for_auxiliary is False
    assert rule.expected_values_by_data_type == {
        "real": 1.0e20,
        "double": 1.0e20,
    }


def test_cmip7_config_rejects_none_nominal_resolution_only_for_hxy():
    checker = Cmip7ProjectCheck()
    checker._load_split_config()
    rule = checker.config.coordinates.registry.nominal_resolution

    assert rule.severity == "H"
    assert rule.none_value == "None"
    assert rule.none_forbidden_horizontal_labels == ["hxy"]


@pytest.mark.parametrize(
    ("horizontal_label", "nominal_resolution", "fails"),
    [
        ("hxy", "None", True),
        ("hxy", "100 km", False),
        ("hy", "None", False),
        ("hy", "100 km", False),
        ("hm", "None", False),
        ("hm", "100 km", False),
    ],
)
def test_nominal_resolution_none_policy_uses_branded_horizontal_label(
    nc,
    horizontal_label,
    nominal_resolution,
    fails,
):
    nc.nominal_resolution = nominal_resolution
    nc.horizontal_label = "hy" if horizontal_label == "hxy" else "hxy"
    cv = catalog({})
    cv.branded_variable["horizontal_label"] = {"id": horizontal_label}
    policy = CoordinateNominalResolutionRule(
        severity="H",
        none_value="None",
        none_forbidden_horizontal_labels=["hxy"],
    )

    results = check_coordinate_catalog(
        nc,
        cv,
        severities={"nominal_resolution": BaseCheck.HIGH},
        nominal_resolution_policy=policy,
    )
    result = next(
        result
        for result in results
        if result.name == "[COORD011] Nominal horizontal resolution"
    )

    assert bool(result.msgs) is fails
    if fails:
        assert "expected horizontal_label is 'hxy'" in result.msgs[0]


def test_nominal_resolution_policy_leaves_missing_attribute_to_attr001(nc):
    cv = catalog({})
    cv.branded_variable["horizontal_label"] = {"id": "hxy"}
    policy = CoordinateNominalResolutionRule(
        severity="H",
        none_value="None",
        none_forbidden_horizontal_labels=["hxy"],
    )

    results = check_coordinate_catalog(
        nc,
        cv,
        severities={"nominal_resolution": BaseCheck.HIGH},
        nominal_resolution_policy=policy,
        nominal_resolution_presence_delegated=True,
    )

    assert messages(results) == []


def test_attr001_owns_missing_nominal_resolution_while_coord011_is_enabled(
    nc,
    monkeypatch,
):
    class NominalResolutionValidator:
        _specs = [
            SimpleNamespace(
                source_collection="nominal_resolution",
                attr_field_name=None,
                attr_field_value_type="string",
            )
        ]

        @staticmethod
        def validate(attributes, filename=None):
            return GAReport(
                project_id="cmip7",
                filename=filename or "",
                missing=["nominal_resolution"],
                results=[],
            )

    monkeypatch.setattr(
        "plugins.wcrp_base.get_global_attribute_validator",
        lambda project_id: NominalResolutionValidator(),
    )
    checker = Cmip7ProjectCheck()
    checker._load_split_config()
    nominal_rule = checker.config.global_.attributes["nominal_resolution"]
    checker.config.global_.attributes.clear()
    checker.config.global_.attributes["nominal_resolution"] = nominal_rule
    checker._coordinate_catalog = catalog({})
    checker._coordinate_catalog.branded_variable["horizontal_label"] = {
        "id": "hxy"
    }

    attribute_results = checker.check_Global_Attributes(nc)
    coordinate_results = checker.check_Coordinate_Standard(nc)

    attr001 = next(
        result
        for result in attribute_results
        if result.name == "[ATTR001] Global attribute 'nominal_resolution' existence"
    )
    coord011 = next(
        result
        for result in coordinate_results
        if result.name == "[COORD011] Nominal horizontal resolution"
    )
    assert attr001.msgs == ["Required global attribute 'nominal_resolution' is missing."]
    assert coord011.msgs == []


def test_nominal_resolution_policy_owns_missing_attribute_when_attr001_is_disabled(
    nc,
):
    cv = catalog({})
    cv.branded_variable["horizontal_label"] = {"id": "hxy"}
    policy = CoordinateNominalResolutionRule(
        severity="H",
        none_value="None",
        none_forbidden_horizontal_labels=["hxy"],
    )

    results = check_coordinate_catalog(
        nc,
        cv,
        severities={"nominal_resolution": BaseCheck.HIGH},
        nominal_resolution_policy=policy,
        nominal_resolution_presence_delegated=False,
    )

    assert messages(results) == [
        "Global attribute 'nominal_resolution' is missing, so the configured "
        "nominal-resolution policy could not be evaluated."
    ]


def test_cmip7_nominal_resolution_uses_coord011_when_attr001_rule_is_disabled(nc):
    checker = Cmip7ProjectCheck()
    checker._load_split_config()
    checker.config.global_.attributes.pop("nominal_resolution")
    checker._coordinate_catalog = catalog({})
    checker._coordinate_catalog.branded_variable["horizontal_label"] = {
        "id": "hxy"
    }

    results = checker.check_Coordinate_Standard(nc)
    result = next(
        result
        for result in results
        if result.name == "[COORD011] Nominal horizontal resolution"
    )

    assert result.msgs == [
        "Global attribute 'nominal_resolution' is missing, so the configured "
        "nominal-resolution policy could not be evaluated."
    ]


def test_cmip7_config_allows_unset_computed_standard_name():
    checker = Cmip7ProjectCheck()
    checker._load_split_config()
    assert checker.config.coordinates.registry.attributes.allowed_when_unset == [
        "computed_standard_name"
    ]
    assert (
        checker.config.coordinates.registry.attributes.allowed_when_unset_severity
        == "L"
    )
    assert (
        checker.config.coordinates.registry.associations.unstructured_latitude_longitude_for
        == ["site"]
    )


def test_grid_without_resolvable_metadata_reports_one_decisive_failure(nc):
    result = check_coordinate_catalog(
        nc,
        grid_catalog(),
        severities=FAMILIES,
        grid_resolution_error=(
            "The file has no non-empty global 'grid_label' attribute."
        ),
    )
    found = messages(result)
    assert sum("horizontal grid could not be verified" in msg for msg in found) == 1
    assert not any("coordinate order" in msg for msg in found)


def test_cmip7_setup_resolves_grid_label_once(nc, monkeypatch):
    nc.branded_variable = "ta_ti-u-hxy-air"
    nc.grid_label = "g100"
    monkeypatch.setattr(
        "plugins.cmip7.cmip7.load_catalog", lambda *args, **kw: grid_catalog()
    )
    calls = []

    def grid_metadata(label):
        calls.append(label)
        return {
            "id": label,
            "grid_type": {"id": "regular_latitude_longitude"},
            "grid_mapping": {"id": "latitude_longitude"},
            "n_cells": 64800,
        }

    monkeypatch.setattr("plugins.cmip7.cmip7.load_grid_metadata", grid_metadata)
    checker = Cmip7ProjectCheck()
    checker.setup(nc)
    assert checker._coordinate_grid_topology == "rectilinear"
    assert checker._coordinate_grid_error is None
    assert checker._coordinate_grid_metadata["n_cells"] == 64800
    assert calls == ["g100"]


def test_cmip7_setup_skips_parent_grid_count_for_global_mean(nc, monkeypatch):
    nc.branded_variable = "ta_ti-u-hxy-air"
    nc.grid_label = "g100"
    nc.createVariable("ta", "f4")
    monkeypatch.setattr(
        "plugins.cmip7.cmip7.load_catalog", lambda *args, **kw: catalog({})
    )
    monkeypatch.setattr(
        "plugins.cmip7.cmip7.load_grid_metadata",
        lambda label: {"id": label, "n_cells": 64800},
    )

    checker = Cmip7ProjectCheck()
    checker.setup(nc)
    results = checker.check_Coordinate_Standard(nc)

    consistency = next(
        result for result in results if result.name.endswith("grid cell count")
    )
    assert checker._coordinate_grid_topology is None
    assert consistency.weight == BaseCheck.MEDIUM
    assert consistency.value == (1, 1)
    assert not consistency.msgs


def test_cmip7_missing_grid_label_is_one_high_grid_failure(nc, monkeypatch):
    nc.branded_variable = "ta_ti-u-hxy-air"
    monkeypatch.setattr(
        "plugins.cmip7.cmip7.load_catalog", lambda *args, **kw: grid_catalog()
    )
    checker = Cmip7ProjectCheck()
    checker.setup(nc)
    results = checker.check_Coordinate_Standard(nc)
    grid_result = next(
        result for result in results if result.name.endswith("grid coordinates")
    )
    assert grid_result.weight == BaseCheck.HIGH
    assert (
        sum("horizontal grid could not be verified" in msg for msg in grid_result.msgs)
        == 1
    )
    assert "grid_label" in grid_result.msgs[0]


def test_cmip7_grid_metadata_failure_is_one_grid_finding(nc, monkeypatch):
    nc.branded_variable = "ta_ti-u-hxy-air"
    nc.grid_label = "g126"
    monkeypatch.setattr(
        "plugins.cmip7.cmip7.load_catalog", lambda *args, **kw: grid_catalog()
    )

    def fail(_label):
        raise CoordinateMetadataError(
            "ESGVoc failed while reading registered grid 'g126': "
            "RuntimeError: database is locked"
        )

    monkeypatch.setattr("plugins.cmip7.cmip7.load_grid_metadata", fail)
    checker = Cmip7ProjectCheck()
    checker.setup(nc)

    assert checker._coordinate_setup_error is None
    results = checker.check_Coordinate_Standard(nc)
    grid_result = next(
        result for result in results if result.name.endswith("grid coordinates")
    )
    assert sum("database is locked" in msg for msg in grid_result.msgs) == 1


def test_numeric_coordinate_follows_declared_bounds_and_uses_cmor_tolerance(nc):
    nc.createDimension("plev", 2)
    nc.createDimension("bnds", 2)
    plev = nc.createVariable("plev", "f8", ("plev",))
    plev[:] = [1000.5, 500.0]
    plev.axis = "Z"
    plev.standard_name = "air_pressure"
    plev.units = "Pa"
    plev.positive = "down"
    plev.bounds = "pressure_edges"
    bounds = nc.createVariable("pressure_edges", "f8", ("plev", "bnds"))
    bounds[:] = [[1250.0, 750.0], [750.0, 250.0]]
    nc.createVariable("ta", "f4", ("plev",))

    entry = coordinate(
        "plev2",
        "standard_1d",
        "plev",
        axis="Z",
        cf_standard_name="air_pressure",
        units="Pa",
        positive="down",
        stored_direction="decreasing",
        coordinate_values=[1000.0, 500.0],
        coordinate_bounds=[1250.0, 750.0, 250.0],
        tolerance=1.0,
        valid_min=0.0,
        valid_max=1100.0,
        bounds_required=True,
    )
    result = check_coordinate_catalog(
        nc, catalog({"plev2": entry}), severities=FAMILIES
    )
    found = messages(result)
    assert any("recommended name is 'plev_bnds'" in msg for msg in found)
    assert not any("does not exist" in msg for msg in found)
    assert not any("does not contain requested" in msg for msg in found)
    assert not any("overlapping" in msg for msg in found)


def test_valid_range_slack_is_symmetric_at_zero_without_allowing_half_a_cell(nc):
    nc.createDimension("lon", 2)
    lon = nc.createVariable("lon", "f8", ("lon",))
    lon[:] = [-0.0003, 360.0003]
    lon.standard_name = "longitude"
    lon.units = "degrees_east"
    nc.createVariable("ta", "f4", ("lon",))
    entry = coordinate(
        "longitude",
        "standard_1d",
        "lon",
        cf_standard_name="longitude",
        units="degrees_east",
        valid_min=0.0,
        valid_max=360.0,
    )

    result = check_coordinate_catalog(
        nc, catalog({"longitude": entry}), severities=FAMILIES
    )
    valid_range = next(item for item in result if "COORD006" in item.name)
    assert valid_range.weight == BaseCheck.HIGH
    assert valid_range.value == (1, 1)

    lon[:] = [-0.5, 360.5]
    result = check_coordinate_catalog(
        nc, catalog({"longitude": entry}), severities=FAMILIES
    )
    found = messages(result)
    assert any("-0.5 below required valid_min=0.0" in msg for msg in found)
    assert any("360.5 above required valid_max=360.0" in msg for msg in found)


@pytest.mark.parametrize("wrapped_upper", [0.5, 360.5])
def test_longitude_bounds_are_checked_on_the_parent_cyclic_branch(
    nc, wrapped_upper
):
    nc.createDimension("lon", 2)
    nc.createDimension("bnds", 2)
    lon = nc.createVariable("lon", "f8", ("lon",))
    lon[:] = [0.0, 1.0]
    lon.standard_name = "longitude"
    lon.units = "degrees_east"
    lon.bounds = "lon_bnds"
    bounds = nc.createVariable("lon_bnds", "f8", ("lon", "bnds"))
    bounds[:] = [[359.5, wrapped_upper], [0.5, 1.5]]
    nc.createVariable("ta", "f4", ("lon",))
    entry = coordinate(
        "longitude",
        "standard_1d",
        "lon",
        cf_standard_name="longitude",
        units="degrees_east",
        stored_direction="increasing",
        bounds_required=True,
        coordinate_bounds=[359.5, 360.5, 361.5],
        valid_min=0.0,
        valid_max=360.0,
    )

    result = check_coordinate_catalog(
        nc, catalog({"longitude": entry}), severities=FAMILIES
    )
    assert next(item for item in result if "COORD008" in item.name).value == (1, 1)
    assert next(item for item in result if "COORD007" in item.name).value == (1, 1)


def test_decreasing_longitude_bounds_are_checked_on_the_parent_cyclic_branch(nc):
    nc.createDimension("lon", 2)
    nc.createDimension("bnds", 2)
    lon = nc.createVariable("lon", "f8", ("lon",))
    lon[:] = [1.0, 0.0]
    lon.standard_name = "longitude"
    lon.bounds = "lon_bnds"
    nc.createVariable("lon_bnds", "f8", ("lon", "bnds"))[:] = [
        [1.5, 0.5],
        [0.5, 359.5],
    ]
    nc.createVariable("ta", "f4", ("lon",))
    entry = coordinate(
        "longitude",
        "standard_1d",
        "lon",
        cf_standard_name="longitude",
        stored_direction="decreasing",
        bounds_required=True,
    )

    result = check_coordinate_catalog(
        nc, catalog({"longitude": entry}), severities=FAMILIES
    )
    assert next(item for item in result if "COORD008" in item.name).value == (1, 1)


def test_numeric_coordinate_without_stored_direction_is_strictly_monotonic(nc):
    nc.createDimension("rho", 3)
    rho = nc.createVariable("rho", "f8", ("rho",))
    rho[:] = [1027.0, 1026.0, 1025.0]
    nc.createVariable("ta", "f4", ("rho",))
    entry = coordinate("rho", "standard_1d", "rho")

    result = check_coordinate_catalog(nc, catalog({"rho": entry}), severities=FAMILIES)
    direction = next(item for item in result if "COORD005" in item.name)
    assert direction.value == (1, 1)

    rho[:] = [1027.0, 1025.0, 1026.0]
    result = check_coordinate_catalog(nc, catalog({"rho": entry}), severities=FAMILIES)
    assert any(
        "'rho' is not strictly monotonic (increasing or decreasing)" in msg
        for msg in messages(result)
    )


@pytest.mark.parametrize("attribute", ["axis", "standard_name", "units", "positive"])
@pytest.mark.parametrize("file_value", ["unexpected", ""])
def test_ordinary_empty_cv_attribute_requires_file_attribute_absence(
    nc, attribute, file_value
):
    nc.createDimension("z", 2)
    variable = nc.createVariable("z", "f8", ("z",))
    variable[:] = [0.0, 1.0]
    variable.long_name = "z coordinate"
    variable.setncattr(attribute, file_value)
    nc.createVariable("ta", "f4", ("z",))

    result = check_coordinate_catalog(
        nc,
        catalog({"z": coordinate("z", "standard_1d", "z")}),
        severities=FAMILIES,
    )

    metadata = next(item for item in result if "COORD003" in item.name)
    assert metadata.weight == BaseCheck.HIGH
    assert any(
        f"defines {attribute}=" in message and "attribute to be absent" in message
        for message in metadata.msgs
    )

    result = check_coordinate_catalog(
        nc,
        catalog({"z": coordinate("z", "standard_1d", "z")}),
        severities=FAMILIES_WITH_INFORMATION,
        attributes_allowed_when_unset=(attribute,),
    )
    assert not any(
        f"defines {attribute}=" in message and "attribute to be absent" in message
        for message in messages(result)
    )
    information = next(item for item in result if "COORD004a" in item.name)
    assert information.weight == BaseCheck.LOW
    assert any(
        f"defines optional attribute {attribute}=" in message
        and "this value cannot be verified" in message
        for message in information.msgs
    )


@pytest.mark.parametrize(
    ("standard_name", "positive", "coordinate_values"),
    [
        ("air_pressure", "down", [1000.0, -1.0]),
        ("height", "up", [-1.0, 0.0]),
        ("depth", "down", [-1.0, 0.0]),
    ],
)
def test_direct_vertical_coordinates_have_valid_physical_values(
    nc, standard_name, positive, coordinate_values
):
    nc.createDimension("z", 2)
    variable = nc.createVariable("z", "f8", ("z",))
    variable[:] = coordinate_values
    variable.axis = "Z"
    variable.standard_name = standard_name
    variable.positive = positive
    nc.createVariable("ta", "f4", ("z",))
    entry = coordinate(
        "z",
        "standard_1d",
        "z",
        axis="Z",
        cf_standard_name=standard_name,
        positive=positive,
        stored_direction=(
            "decreasing" if standard_name == "air_pressure" else "increasing"
        ),
    )

    result = check_coordinate_catalog(nc, catalog({"z": entry}), severities=FAMILIES)

    assert any(
        f"standard_name='{standard_name}'" in message and "physical values" in message
        for message in messages(result)
    )

    result = check_coordinate_catalog(
        nc,
        catalog({"z": entry}),
        severities=FAMILIES,
        check_direct_physical_values=False,
    )
    assert not any("physical values" in message for message in messages(result))


def test_direct_physical_value_exception_is_contained(nc, monkeypatch):
    variable = nc.createVariable("z", "f8")
    findings = Findings({"direction": BaseCheck.HIGH})
    monkeypatch.setattr(
        "checks.coordinate_checks.validation.numeric_values",
        lambda unused: (_ for _ in ()).throw(RuntimeError("unreadable values")),
    )

    check_direct_vertical_values(
        findings,
        variable,
        "z",
        {"cf_standard_name": "height"},
    )

    result = findings.results()[0]
    assert any("RuntimeError: unreadable values" in message for message in result.msgs)


def test_latitude_stored_direction_is_checked_by_coordinate_catalog(nc):
    nc.createDimension("lat", 3)
    lat = nc.createVariable("lat", "f8", ("lat",))
    lat[:] = [45.0, 0.0, -45.0]
    nc.createVariable("ta", "f4", ("lat",))
    entry = coordinate(
        "latitude",
        "standard_1d",
        "lat",
        cf_standard_name="latitude",
        stored_direction="increasing",
    )

    result = check_coordinate_catalog(
        nc, catalog({"latitude": entry}), severities=FAMILIES
    )
    assert any(
        "'lat' is strictly decreasing; the required stored_direction is "
        "strictly increasing" in msg
        for msg in messages(result)
    )


def test_time_monotonicity_remains_outside_coordinate_catalog(nc):
    nc.createDimension("time", 3)
    time = nc.createVariable("time", "f8", ("time",))
    time[:] = [0.0, 2.0, 1.0]
    time.axis = "T"
    time.standard_name = "time"
    time.units = "days since 2000-01-01"
    time.calendar = "standard"
    nc.createVariable("ta", "f4", ("time",))
    entry = coordinate(
        "time",
        "standard_1d",
        "time",
        axis="T",
        cf_standard_name="time",
        units="days since ?",
    )

    result = check_coordinate_catalog(nc, catalog({"time": entry}), severities=FAMILIES)
    direction = next(item for item in result if "COORD005" in item.name)
    assert direction.value == (1, 1)


def test_time002_uses_esgvoc_time_out_name_without_duplicating_coord008(nc):
    nc.createDimension("forecast_time", 2)
    nc.createDimension("bnds", 2)
    time = nc.createVariable("forecast_time", "f8", ("forecast_time",))
    time[:] = [1.0, 4.0]
    time.axis = "T"
    time.standard_name = "time"
    time.units = "days since 2000-01-01"
    time.calendar = "standard"
    time.bounds = "forecast_time_bnds"
    nc.createVariable("forecast_time_bnds", "f8", ("forecast_time", "bnds"))[:] = [
        [0.0, 2.0],
        [2.0, 3.0],
    ]
    nc.createVariable("ta", "f4", ("forecast_time",))
    entry = coordinate(
        "time_custom",
        "standard_1d",
        "forecast_time",
        axis="T",
        cf_standard_name="time",
        units="days since ?",
        bounds_required=True,
    )

    checker = Cmip7ProjectCheck()
    checker._load_split_config()
    checker._coordinate_catalog = catalog({"time_custom": entry})
    result = checker.check_Coordinate_Standard(nc)

    time002 = next(item for item in result if "TIME002" in item.name)
    assert time002.weight == BaseCheck.HIGH
    assert any("'forecast_time' value lies outside" in msg for msg in time002.msgs)
    coord008 = next(item for item in result if "COORD008" in item.name)
    assert not any("outside its bounds" in msg for msg in coord008.msgs)


def test_time002_owns_regular_time_bounds_shape(nc):
    nc.createDimension("forecast_time", 2)
    nc.createDimension("three", 3)
    time = nc.createVariable("forecast_time", "f8", ("forecast_time",))
    time[:] = [1.0, 4.0]
    time.axis = "T"
    time.standard_name = "time"
    time.units = "days since 2000-01-01"
    time.calendar = "standard"
    time.bounds = "forecast_time_bnds"
    nc.createVariable("forecast_time_bnds", "f8", ("forecast_time", "three"))
    nc.createVariable("ta", "f4", ("forecast_time",))
    entry = coordinate(
        "time_custom",
        "standard_1d",
        "forecast_time",
        axis="T",
        cf_standard_name="time",
        units="days since ?",
        bounds_required=True,
    )

    checker = Cmip7ProjectCheck()
    checker._load_split_config()
    checker._coordinate_catalog = catalog({"time_custom": entry})
    result = checker.check_Coordinate_Standard(nc)

    time002 = next(item for item in result if "TIME002" in item.name)
    assert any(
        "required for forecast_time_bnds to have shape (n, 2)" in msg
        for msg in time002.msgs
    )
    coord008 = next(item for item in result if "COORD008" in item.name)
    assert not any("expected dimensions" in msg for msg in coord008.msgs)


def test_coord008_retains_time_bounds_parent_dimension_identity(nc):
    nc.createDimension("time", 2)
    nc.createDimension("other", 2)
    nc.createDimension("bnds", 2)
    time = nc.createVariable("time", "f8", ("time",))
    time[:] = [1.0, 3.0]
    time.axis = "T"
    time.standard_name = "time"
    time.units = "days since 2000-01-01"
    time.calendar = "standard"
    time.bounds = "time_bnds"
    nc.createVariable("time_bnds", "f8", ("other", "bnds"))[:] = [
        [0.0, 2.0],
        [2.0, 4.0],
    ]
    nc.createVariable("ta", "f4", ("time",))
    entry = coordinate(
        "time",
        "standard_1d",
        "time",
        axis="T",
        cf_standard_name="time",
        units="days since ?",
        bounds_required=True,
    )

    checker = Cmip7ProjectCheck()
    checker._load_split_config()
    checker._coordinate_catalog = catalog({"time": entry})
    result = checker.check_Coordinate_Standard(nc)

    time002 = next(item for item in result if "TIME002" in item.name)
    assert time002.value == (1, 1)
    coord008 = next(item for item in result if "COORD008" in item.name)
    assert any(
        "expected the parent time coordinate dimension 'time'" in msg
        for msg in coord008.msgs
    )


def test_original_calendar_enum_is_retained_without_duplicate_presence_checks(nc):
    nc.createDimension("time", 2)
    time = nc.createVariable("time", "f8", ("time",))
    time[:] = [0.0, 1.0]
    time.axis = "T"
    time.standard_name = "time"
    time.units = "days since 2000-01-01"
    time.calendar = "julian"
    nc.createVariable("ta", "f4", ("time",))
    entry = coordinate(
        "time",
        "standard_1d",
        "time",
        axis="T",
        cf_standard_name="time",
        units="days since ?",
    )

    checker = Cmip7ProjectCheck()
    checker._load_split_config()
    checker._coordinate_catalog = catalog({"time": entry})
    result = checker.check_Coordinates(nc)

    calendar = [item for item in result if "calendar" in item.name.lower()]
    enum = [item for item in calendar if "[ATTR004]" in item.name]
    assert len(enum) == 1
    assert enum[0].value[0] == enum[0].value[1]
    assert not enum[0].msgs
    assert not any("[ATTR001]" in item.name for item in calendar)

    time.delncattr("calendar")
    standard_result = checker.check_Coordinate_Standard(nc)
    original_result = checker.check_Coordinates(nc)
    missing = [
        msg
        for msg in messages(standard_result + original_result)
        if "missing calendar" in msg
    ]
    assert len(missing) == 1
    assert not any("[ATTR001]" in item.name for item in original_result)


def test_bounds_follow_inferred_parent_direction_inside_and_between_pairs(nc):
    nc.createDimension("lat", 2)
    nc.createDimension("bnds", 2)
    lat = nc.createVariable("lat", "f8", ("lat",))
    lat[:] = [-45.0, 45.0]
    lat.bounds = "lat_bnds"
    bounds = nc.createVariable("lat_bnds", "f8", ("lat", "bnds"))
    nc.createVariable("ta", "f4", ("lat",))
    entry = coordinate(
        "latitude",
        "standard_1d",
        "lat",
        cf_standard_name="latitude",
        bounds_required=True,
    )

    bounds[:] = [[-10.0, -90.0], [10.0, 90.0]]
    result = check_coordinate_catalog(
        nc, catalog({"latitude": entry}), severities=FAMILIES
    )
    assert any(
        "bounds pairs that are not strictly increasing" in msg
        for msg in messages(result)
    )

    bounds[:] = [[-90.0, -10.0], [-100.0, 90.0]]
    result = check_coordinate_catalog(
        nc, catalog({"latitude": entry}), severities=FAMILIES
    )
    assert any(
        "not strictly increasing between successive cells" in msg
        for msg in messages(result)
    )


def test_bounds_dimension_name_is_a_configurable_recommendation(nc):
    nc.createDimension("lat", 2)
    nc.createDimension("nv", 2)
    lat = nc.createVariable("lat", "f8", ("lat",))
    lat[:] = [-45.0, 45.0]
    lat.bounds = "lat_bnds"
    nc.createVariable("lat_bnds", "f8", ("lat", "nv"))[:] = [
        [-90.0, 0.0],
        [0.0, 90.0],
    ]
    nc.createVariable("ta", "f4", ("lat",))
    entry = coordinate(
        "latitude",
        "standard_1d",
        "lat",
        cf_standard_name="latitude",
        bounds_required=True,
    )

    result = check_coordinate_catalog(
        nc, catalog({"latitude": entry}), severities=FAMILIES
    )
    naming = next(item for item in result if "COORD009" in item.name)
    assert naming.weight == BaseCheck.MEDIUM
    assert any(
        "trailing dimension 'nv'" in msg and "recommended name is 'bnds'" in msg
        for msg in naming.msgs
    )

    high_naming_severities = {**FAMILIES, "bounds_name": BaseCheck.HIGH}
    result = check_coordinate_catalog(
        nc,
        catalog({"latitude": entry}),
        severities=high_naming_severities,
    )
    naming = next(item for item in result if "COORD009" in item.name)
    assert naming.weight == BaseCheck.HIGH
    assert any("configured required name is 'bnds'" in msg for msg in naming.msgs)
    assert not any("recommended name" in msg for msg in naming.msgs)

    result = check_coordinate_catalog(
        nc,
        catalog({"latitude": entry}),
        severities=FAMILIES,
        bounds_dimension_name="nv",
    )
    naming = next(item for item in result if "COORD009" in item.name)
    assert naming.value == (1, 1)


def test_cmip7_bounds_dimension_name_uses_required_naming_family(nc):
    nc.createDimension("lat", 2)
    nc.createDimension("nv", 2)
    lat = nc.createVariable("lat", "f8", ("lat",))
    lat[:] = [-45.0, 45.0]
    lat.bounds = "lat_bnds"
    nc.createVariable("lat_bnds", "f8", ("lat", "nv"))[:] = [
        [-90.0, 0.0],
        [0.0, 90.0],
    ]
    nc.createVariable("ta", "f4", ("lat",))
    entry = coordinate(
        "latitude",
        "standard_1d",
        "lat",
        cf_standard_name="latitude",
        bounds_required=True,
    )

    result = check_coordinate_catalog(
        nc,
        catalog({"latitude": entry}),
        severities=CMIP7_NAMING_FAMILIES,
    )

    required = next(
        item
        for item in result
        if item.name == "[COORD009] Coordinate bounds naming"
    )
    recommended = next(
        item
        for item in result
        if item.name == "[COORD009] Coordinate bounds naming recommendations"
    )
    assert required.weight == BaseCheck.HIGH
    assert any("configured required name is 'bnds'" in msg for msg in required.msgs)
    assert recommended.weight == BaseCheck.MEDIUM
    assert recommended.msgs == []


def test_identity_message_wording_follows_configured_severity(nc):
    entry = coordinate("depth", "standard_1d", "depth")
    severities = {"identity": BaseCheck.MEDIUM}

    result = check_coordinate_catalog(
        nc,
        catalog({"depth": entry}),
        severities=severities,
    )

    identity = next(item for item in result if "COORD001" in item.name)
    assert identity.weight == BaseCheck.MEDIUM
    assert any(
        "recommended one-dimensional coordinate 'depth'" in msg for msg in identity.msgs
    )
    assert not any(
        "required one-dimensional coordinate" in msg for msg in identity.msgs
    )


@pytest.mark.parametrize(
    ("severity", "noun"),
    [
        (BaseCheck.HIGH, "requirements"),
        (BaseCheck.MEDIUM, "recommendations"),
        (BaseCheck.LOW, "suggestions"),
    ],
)
def test_coord004_label_wording_follows_configured_severity(nc, severity, noun):
    entry = coordinate("depth", "standard_1d", "depth")
    severities = {**FAMILIES, "recommendations": severity}

    result = check_coordinate_catalog(
        nc,
        catalog({"depth": entry}),
        severities=severities,
    )

    recommendations = next(item for item in result if "COORD004" in item.name)
    assert recommendations.weight == severity
    assert noun in recommendations.name


@pytest.mark.parametrize(
    "dimensions",
    [("bnds", "lat"), ("other", "bnds")],
)
def test_bounds_require_parent_dimension_first_and_size_two_last(nc, dimensions):
    nc.createDimension("lat", 3)
    nc.createDimension("other", 3)
    nc.createDimension("bnds", 2)
    lat = nc.createVariable("lat", "f8", ("lat",))
    lat[:] = [-45.0, 0.0, 45.0]
    lat.bounds = "lat_bnds"
    nc.createVariable("lat_bnds", "f8", dimensions)
    nc.createVariable("ta", "f4", ("lat",))
    entry = coordinate(
        "latitude",
        "standard_1d",
        "lat",
        cf_standard_name="latitude",
        bounds_required=True,
    )

    result = check_coordinate_catalog(
        nc, catalog({"latitude": entry}), severities=FAMILIES
    )
    structural = next(item for item in result if "COORD008" in item.name)
    assert structural.weight == BaseCheck.HIGH
    assert any(
        "expected dimensions ('lat', <size-2>)" in msg for msg in structural.msgs
    )


def test_required_bounds_attribute_is_not_inferred_from_expected_variable(nc):
    nc.createDimension("lat", 2)
    nc.createDimension("bnds", 2)
    lat = nc.createVariable("lat", "f8", ("lat",))
    lat[:] = [-30, 30]
    lat.axis = "Y"
    lat.standard_name = "latitude"
    lat.units = "degrees_north"
    nc.createVariable("lat_bnds", "f8", ("lat", "bnds"))
    nc.createVariable("ta", "f4", ("lat",))
    entry = coordinate(
        "latitude_band",
        "standard_1d",
        "lat",
        axis="Y",
        cf_standard_name="latitude",
        units="degrees_north",
        stored_direction="increasing",
        bounds_required=True,
    )
    result = check_coordinate_catalog(
        nc, catalog({"latitude_band": entry}), severities=FAMILIES
    )
    found = messages(result)
    assert any(
        "required for 'lat' to have a 'bounds' attribute" in msg for msg in found
    )
    assert not any("recommended name" in msg for msg in found)


def test_scalar_uses_units_and_valid_range_but_not_tolerance(nc):
    height = nc.createVariable("height", "f8")
    height.assignValue(2.5)
    height.axis = "Z"
    height.standard_name = "height"
    height.units = "cm"
    height.positive = "up"
    ta = nc.createVariable("ta", "f4")
    ta.coordinates = "height"
    entry = coordinate(
        "height2m",
        "scalar",
        "height",
        axis="Z",
        cf_standard_name="height",
        units="m",
        positive="up",
        coordinate_values=[2.0],
        tolerance=1000.0,
        valid_min=0.0,
        valid_max=3.0,
    )
    result = check_coordinate_catalog(
        nc, catalog({"height2m": entry}), severities=FAMILIES
    )
    found = messages(result)
    assert any("convertible to, but not identical" in msg for msg in found)
    assert any("recommended value is 2.0" in msg for msg in found)
    assert not any("permitted absolute" in msg for msg in found)


def test_scalar_direct_values_allow_only_float_precision_noise(nc):
    nc.createDimension("bnds", 2)
    depth = nc.createVariable("depth", "f8")
    depth.assignValue(549.9999999999)
    depth.bounds = "depth_bnds"
    bounds = nc.createVariable("depth_bnds", "f8", ("bnds",))
    bounds[:] = [500.0000000001, 599.9999999999]
    ta = nc.createVariable("ta", "f4")
    ta.coordinates = "depth"
    entry = coordinate(
        "depth550m",
        "scalar",
        "depth",
        coordinate_values=[550.0],
        coordinate_bounds=[500.0, 600.0],
        bounds_required=True,
    )

    result = check_coordinate_catalog(
        nc, catalog({"depth550m": entry}), severities=FAMILIES
    )
    requested_values = next(item for item in result if "COORD007" in item.name)
    assert requested_values.value == (1, 1)

    depth.assignValue(549.99)
    bounds[:] = [500.0, 599.99]
    result = check_coordinate_catalog(
        nc, catalog({"depth550m": entry}), severities=FAMILIES
    )
    found = messages(result)
    assert any(
        "Scalar coordinate 'depth'=549.99" in message and "value is 550.0" in message
        for message in found
    )
    assert any(
        "Scalar bounds 'depth_bnds'=[500.0, 599.99]" in message for message in found
    )


def test_scalar_missing_value_attributes_are_prohibited_independently(nc):
    height = nc.createVariable("height", "f8", fill_value=np.float64(1.0e20))
    height.assignValue(2.0)
    height.missing_value = np.float64(1.0e20)
    ta = nc.createVariable("ta", "f4")
    ta.coordinates = "height"
    entry = coordinate(
        "height2m",
        "scalar",
        "height",
        coordinate_values=[2.0],
    )

    result = check_coordinate_catalog(
        nc,
        catalog({"height2m": entry}),
        severities=FAMILIES,
        missing_value_attribute_policy=missing_value_policy(),
    )

    configured = next(
        item
        for item in result
        if "Prohibited coordinate missing-value attributes" in item.name
    )
    requested = next(item for item in result if "COORD007" in item.name)
    assert configured.weight == BaseCheck.HIGH
    assert len(configured.msgs) == 1
    assert "Scalar coordinate 'height'" in configured.msgs[0]
    assert "['_FillValue', 'missing_value']" in configured.msgs[0]
    assert requested.value == (1, 1)


def test_scalar_nan_missing_value_is_owned_by_high_integrity_check(nc):
    height = nc.createVariable("height", "f8", fill_value=np.float64(np.nan))
    height.assignValue(2.0)
    ta = nc.createVariable("ta", "f4")
    ta.coordinates = "height"
    entry = coordinate(
        "height2m",
        "scalar",
        "height",
        coordinate_values=[2.0],
    )

    result = check_coordinate_catalog(
        nc,
        catalog({"height2m": entry}),
        severities=FAMILIES,
        missing_value_attribute_policy=missing_value_policy(),
    )

    integrity = next(
        item for item in result if "missing-value attribute integrity" in item.name
    )
    configured = next(
        item
        for item in result
        if "Prohibited coordinate missing-value attributes" in item.name
    )
    assert integrity.weight == BaseCheck.HIGH
    assert "Coordinate 'height' defines NaN" in integrity.msgs[0]
    assert configured.value == (1, 1)


def test_character_coordinate_missing_value_attributes_are_prohibited(nc):
    nc.createDimension("basin", 1)
    nc.createDimension("strlen", 1)
    sector = nc.createVariable(
        "sector",
        "S1",
        ("basin", "strlen"),
        fill_value=b"X",
    )
    sector[0, 0] = b"a"
    sector.missing_value = b"X"
    ta = nc.createVariable("ta", "f4", ("basin",))
    ta.coordinates = "sector"
    entry = coordinate(
        "basin",
        "auxiliary",
        "basin",
        data_type="character",
    )

    result = check_coordinate_catalog(
        nc,
        catalog({"basin": entry}),
        severities=FAMILIES,
        missing_value_attribute_policy=missing_value_policy(),
    )

    configured = next(
        item
        for item in result
        if "Prohibited coordinate missing-value attributes" in item.name
    )
    assert configured.weight == BaseCheck.HIGH
    assert len(configured.msgs) == 1
    assert "Character coordinate 'sector'" in configured.msgs[0]


@pytest.mark.parametrize(
    ("data_type", "dtype", "value"),
    [
        ("real", "f4", np.float32(1.0e20)),
        ("double", "f8", np.float64(1.0e20)),
    ],
)
def test_auxiliary_missing_value_attributes_use_storage_type(
    nc,
    data_type,
    dtype,
    value,
):
    nc.createDimension("cell", 1)
    variable = nc.createVariable("latitude", dtype, ("cell",), fill_value=value)
    variable.missing_value = value
    findings = Findings(
        {
            "missing_value_attributes": BaseCheck.MEDIUM,
            "missing_value_integrity": BaseCheck.HIGH,
        },
        missing_value_attribute_policy=missing_value_policy(),
    )

    check_missing_value_attributes(
        findings,
        variable,
        "latitude",
        {"data_type": data_type},
        role="auxiliary",
    )

    assert all(result.value == (1, 1) for result in findings.results())


def test_auxiliary_missing_value_attributes_are_optional(nc):
    nc.createDimension("cell", 1)
    variable = nc.createVariable("latitude", "f8", ("cell",))
    findings = Findings(
        {
            "missing_value_attributes": BaseCheck.MEDIUM,
            "missing_value_integrity": BaseCheck.HIGH,
        },
        missing_value_attribute_policy=missing_value_policy(),
    )

    check_missing_value_attributes(
        findings,
        variable,
        "latitude",
        {"data_type": "double"},
        role="auxiliary",
    )

    assert all(result.value == (1, 1) for result in findings.results())


def test_auxiliary_missing_value_attributes_can_be_required(nc):
    nc.createDimension("cell", 1)
    variable = nc.createVariable("latitude", "f8", ("cell",))
    findings = Findings(
        {
            "missing_value_attributes": BaseCheck.MEDIUM,
            "missing_value_integrity": BaseCheck.HIGH,
        },
        missing_value_attribute_policy=missing_value_policy(required=True),
    )

    check_missing_value_attributes(
        findings,
        variable,
        "latitude",
        {"data_type": "double"},
        role="auxiliary",
    )

    configured, integrity = findings.results()
    assert configured.weight == BaseCheck.MEDIUM
    assert "does not define ['_FillValue', 'missing_value']" in configured.msgs[0]
    assert integrity.value == (1, 1)


def test_auxiliary_configured_missing_value_mismatch_is_medium(nc):
    nc.createDimension("cell", 1)
    variable = nc.createVariable(
        "latitude", "f8", ("cell",), fill_value=np.float64(-999.0)
    )
    variable.missing_value = np.float64(-999.0)
    findings = Findings(
        {
            "missing_value_attributes": BaseCheck.MEDIUM,
            "missing_value_integrity": BaseCheck.HIGH,
        },
        missing_value_attribute_policy=missing_value_policy(),
    )

    check_missing_value_attributes(
        findings,
        variable,
        "latitude",
        {"data_type": "double"},
        role="auxiliary",
    )

    configured, integrity = findings.results()
    assert configured.weight == BaseCheck.MEDIUM
    assert "_FillValue=np.float64(-999.0)" in configured.msgs[0]
    assert "missing_value=np.float64(-999.0)" in configured.msgs[0]
    assert integrity.value == (1, 1)


def test_vertex_missing_value_attributes_use_auxiliary_value_policy(nc):
    nc.createDimension("cell", 1)
    nc.createDimension("vertices", 3)
    variable = nc.createVariable(
        "vertices_longitude",
        "f8",
        ("cell", "vertices"),
        fill_value=np.float64(-999.0),
    )
    findings = Findings(
        {
            "missing_value_attributes": BaseCheck.MEDIUM,
            "missing_value_integrity": BaseCheck.HIGH,
            "missing_value_prohibited": BaseCheck.HIGH,
        },
        missing_value_attribute_policy=missing_value_policy(),
    )

    check_missing_value_attributes(
        findings,
        variable,
        "vertices_longitude",
        {"data_type": "double"},
        role="vertex",
    )

    configured = next(
        item
        for item in findings.results()
        if "Coordinate missing-value attributes" in item.name
    )
    assert configured.weight == BaseCheck.MEDIUM
    assert "Vertex variable 'vertices_longitude'" in configured.msgs[0]
    assert "_FillValue=np.float64(-999.0)" in configured.msgs[0]
    assert "value for data type 'double' is 1e+20" in configured.msgs[0]


@pytest.mark.parametrize(
    ("fill_value", "missing_value", "message"),
    [
        (np.float64(1.0e20), np.float64(-999.0), "both attributes to agree"),
        (np.float64(np.nan), np.float64(np.nan), "defines NaN"),
    ],
)
def test_auxiliary_missing_value_integrity_owns_root_cause(
    nc,
    fill_value,
    missing_value,
    message,
):
    nc.createDimension("cell", 1)
    variable = nc.createVariable(
        "latitude", "f8", ("cell",), fill_value=fill_value
    )
    variable.missing_value = missing_value
    findings = Findings(
        {
            "missing_value_attributes": BaseCheck.MEDIUM,
            "missing_value_integrity": BaseCheck.HIGH,
        },
        missing_value_attribute_policy=missing_value_policy(),
    )

    check_missing_value_attributes(
        findings,
        variable,
        "latitude",
        {"data_type": "double"},
        role="auxiliary",
    )

    configured, integrity = findings.results()
    assert configured.value == (1, 1)
    assert integrity.weight == BaseCheck.HIGH
    assert len(integrity.msgs) == 1
    assert message in integrity.msgs[0]


def test_numeric_coordinate_variable_missing_metadata_remains_cf_owned(nc):
    nc.createDimension("lat", 1)
    variable = nc.createVariable(
        "lat", "f8", ("lat",), fill_value=np.float64(-999.0)
    )
    variable.missing_value = np.float64(-999.0)
    findings = Findings(
        {
            "missing_value_attributes": BaseCheck.MEDIUM,
            "missing_value_integrity": BaseCheck.HIGH,
        },
        missing_value_attribute_policy=missing_value_policy(),
    )

    check_missing_value_attributes(
        findings,
        variable,
        "lat",
        {"data_type": "double"},
        role="coordinate",
    )

    assert all(result.value == (1, 1) for result in findings.results())


def test_missing_coordinate_routes_to_enabled_missing_value_prerequisite(nc):
    entry = coordinate("height2m", "scalar", "height")
    result = check_coordinate_catalog(
        nc,
        catalog({"height2m": entry}),
        severities={
            "missing_value_attributes": BaseCheck.MEDIUM,
            "missing_value_integrity": BaseCheck.HIGH,
        },
        missing_value_attribute_policy=missing_value_policy(),
    )

    integrity = next(
        item for item in result if "missing-value attribute integrity" in item.name
    )
    configured = next(
        item
        for item in result
        if "Coordinate missing-value attributes" in item.name
    )
    assert integrity.weight == BaseCheck.HIGH
    assert "scalar coordinate 'height' is absent" in integrity.msgs[0]
    assert configured.value == (1, 1)


def test_direct_1d_values_allow_only_float_precision_noise(nc):
    nc.createDimension("level", 2)
    level = nc.createVariable("level", "f8", ("level",))
    level[:] = [549.9999999999, 650.0000000001]
    nc.createVariable("ta", "f4", ("level",))
    entry = coordinate(
        "level",
        "standard_1d",
        "level",
        stored_direction="increasing",
        coordinate_values=[550.0, 650.0],
    )

    result = check_coordinate_catalog(
        nc, catalog({"level": entry}), severities=FAMILIES
    )
    requested_values = next(item for item in result if "COORD007" in item.name)
    assert requested_values.value == (1, 1)

    level[:] = [549.99, 650.0]
    result = check_coordinate_catalog(
        nc, catalog({"level": entry}), severities=FAMILIES
    )
    assert any(
        "'level' does not contain requested value(s)" in message
        and "(550.0, 5.51e-10)" in message
        for message in messages(result)
    )


def test_direct_1d_bounds_allow_only_float_precision_noise(nc):
    nc.createDimension("level", 2)
    nc.createDimension("bnds", 2)
    level = nc.createVariable("level", "f8", ("level",))
    level[:] = [550.0, 650.0]
    level.bounds = "level_bnds"
    bounds = nc.createVariable("level_bnds", "f8", ("level", "bnds"))
    bounds[:] = [
        [500.0000000001, 599.9999999999],
        [600.0000000001, 699.9999999999],
    ]
    nc.createVariable("ta", "f4", ("level",))
    entry = coordinate(
        "level",
        "standard_1d",
        "level",
        stored_direction="increasing",
        coordinate_bounds=[500.0, 600.0, 700.0],
        bounds_required=True,
    )

    result = check_coordinate_catalog(
        nc, catalog({"level": entry}), severities=FAMILIES
    )
    requested_values = next(item for item in result if "COORD007" in item.name)
    assert requested_values.value == (1, 1)

    bounds[1, 1] = 699.99
    result = check_coordinate_catalog(
        nc, catalog({"level": entry}), severities=FAMILIES
    )
    assert any(
        "'level_bnds' does not contain requested bound pair [600.0, 700.0]"
        in message
        for message in messages(result)
    )


def test_configured_requested_tolerance_keeps_representation_slack_at_zero(nc):
    nc.createDimension("level", 1)
    level = nc.createVariable("level", "f8", ("level",))
    level[:] = [5.0e-13]
    nc.createVariable("ta", "f4", ("level",))
    entry = coordinate(
        "level",
        "standard_1d",
        "level",
        coordinate_values=[0.0],
        tolerance=1.0,
    )

    result = check_coordinate_catalog(
        nc, catalog({"level": entry}), severities=FAMILIES
    )
    requested_values = next(item for item in result if "COORD007" in item.name)
    assert requested_values.value == (1, 1)


def test_data_dimensions_follow_reverse_esgvoc_cmor_order(nc):
    nc.createDimension("plev", 2)
    nc.createDimension("time", 3)
    for name, axis, standard_name, units in (
        ("plev", "Z", "air_pressure", "Pa"),
        ("time", "T", "time", "days since 2000-01-01"),
    ):
        variable = nc.createVariable(name, "f8", (name,))
        variable.axis = axis
        variable.standard_name = standard_name
        variable.units = units
    nc.variables["plev"].positive = "down"
    nc.variables["time"].calendar = "standard"
    nc.createVariable("ta", "f4", ("plev", "time"))
    coordinates = {
        "plev": coordinate(
            "plev",
            "standard_1d",
            "plev",
            axis="Z",
            cf_standard_name="air_pressure",
            units="Pa",
            positive="down",
        ),
        "time": coordinate(
            "time",
            "standard_1d",
            "time",
            axis="T",
            cf_standard_name="time",
            units="days since ?",
        ),
    }
    result = check_coordinate_catalog(
        nc,
        catalog(coordinates, dimensions=["plev", "time"]),
        severities=FAMILIES,
    )
    assert any(
        "['time', 'plev'] as their required order" in msg for msg in messages(result)
    )


def test_text_auxiliary_requires_sector_but_accepts_extra_unordered_labels(nc):
    nc.createDimension("basin", 3)
    nc.createDimension("strlen", 8)
    sector = nc.createVariable("sector", "S1", ("basin", "strlen"))
    sector[:] = np.asarray(
        [list("atlantic"), list("pacific "), list("indian  ")], dtype="S1"
    )
    sector.standard_name = "region"
    ta = nc.createVariable("ta", "f4", ("basin",))
    ta.coordinates = "sector"
    entry = coordinate(
        "basin",
        "auxiliary",
        "basin",
        data_type="character",
        cf_standard_name="region",
        coordinate_values=["indian", "atlantic"],
    )
    result = check_coordinate_catalog(
        nc, catalog({"basin": entry}), severities=FAMILIES
    )
    assert not any("missing requested label" in msg for msg in messages(result))
    ta.coordinates = ""
    result = check_coordinate_catalog(
        nc, catalog({"basin": entry}), severities=FAMILIES
    )
    assert any(
        "required for 'ta' coordinates attribute to include text auxiliary" in msg
        for msg in messages(result)
    )


@pytest.mark.parametrize("padding", [" ", "\0"])
@pytest.mark.parametrize("labels,missing", [
    (["indian", "atlantic", "pacific"], False),
    (["indian", "atlantic", "atlantic"], False),
    (["indian", "pacific", "arctic"], True),
])
def test_text_auxiliary_padding_and_required_label_membership(nc, padding, labels, missing):
    nc.createDimension("basin", 3)
    nc.createDimension("strlen", 8)
    sector = nc.createVariable("sector", "S1", ("basin", "strlen"))
    sector[:] = np.asarray([list(label.ljust(8, padding)) for label in labels], dtype="S1")
    sector.standard_name = "region"
    nc.createVariable("ta", "f4", ("basin",)).coordinates = "sector"
    entry = coordinate("basin", "auxiliary", "basin", data_type="character",
                       cf_standard_name="region", coordinate_values=["atlantic", "indian"])
    results = check_coordinate_catalog(nc, catalog({"basin": entry}), severities=FAMILIES)
    found = messages(results)
    if missing:
        assert len(found) == 1
        assert "missing requested label(s) ['atlantic']" in found[0]
    else:
        assert found == []


@pytest.mark.parametrize("dimensions,dtype,family", [
    (("strlen", "basin"), "S1", "COORD001"),
    (("basin",), "S1", "COORD001"),
    (("basin", "strlen"), "f8", "COORD001"),
    (("basin", "text_length"), "S1", "COORD004"),
])
def test_text_auxiliary_structure_and_string_dimension(nc, dimensions, dtype, family):
    for dim, size in (("basin", 2), ("strlen", 8), ("text_length", 8)):
        nc.createDimension(dim, size)
    nc.createVariable("sector", dtype, dimensions)
    nc.createVariable("ta", "f4", ("basin",)).coordinates = "sector"
    entry = coordinate("basin", "auxiliary", "basin", data_type="character")
    results = check_coordinate_catalog(nc, catalog({"basin": entry}), severities=FAMILIES)
    assert any(family in result.name and result.msgs for result in results)


@pytest.mark.parametrize("role", ["latitude", "longitude"])
@pytest.mark.parametrize("problem", [None, "wrong-dimension", "scalar", "two-dimensional", "wrong-units", "missing-variable"])
def test_site_pair_reports_individual_coordinate_problems(nc, role, problem):
    # Deliberately use neither 'site' nor conventional lat/lon variable names.
    nc.createDimension("station", 2)
    nc.createDimension("other", 2)
    data = nc.createVariable("ta", "f4", ("station",))
    data.coordinates = "northing easting"
    for current, name, units in (("latitude", "northing", "degrees_north"),
                                  ("longitude", "easting", "degrees_east")):
        affected = current == role
        if affected and problem == "missing-variable":
            continue
        dimensions = ("station",)
        if affected:
            dimensions = {"wrong-dimension": ("other",), "scalar": (),
                          "two-dimensional": ("station", "other")}.get(problem, dimensions)
        var = nc.createVariable(name, "f8", dimensions)
        var[...] = 10.
        var.standard_name = current
        var.units = "m" if affected and problem == "wrong-units" else units
    entry = coordinate("site", "site", "station", data_type="integer")
    results = check_coordinate_catalog(
        nc, catalog({"site": entry}), severities=FAMILIES,
        unstructured_latitude_longitude_for=("site",),
    )
    found = messages(results)
    if problem is None:
        assert found == []
        return
    assert len(found) == 1, found
    assert role in found[0]
    assert_coordinate_families_pass(results, "COORD005", "COORD006", "COORD008")


def test_missing_text_auxiliary_reports_one_prerequisite(nc):
    nc.createDimension("basin", 2)
    nc.createVariable("ta", "f4", ("basin",)).coordinates = "sector"
    entry = coordinate("basin", "auxiliary", "basin", data_type="character",
                       coordinate_values=["atlantic", "indian"])
    results = check_coordinate_catalog(nc, catalog({"basin": entry}), severities=FAMILIES)
    found = messages(results)
    assert len(found) == 1
    assert "'sector'" in found[0] and "absent" in found[0]
    assert_coordinate_families_pass(results, "COORD007", "COORD010")


def test_site_requires_linked_latitude_and_longitude(nc):
    nc.createDimension("site", 2)
    ta = nc.createVariable("ta", "f4", ("site",))
    lat = nc.createVariable("station_lat", "f8", ("site",))
    lat.standard_name = "latitude"
    lat.units = "degrees_north"
    lon = nc.createVariable("station_lon", "f8", ("site",))
    lon.standard_name = "longitude"
    lon.units = "degrees_east"
    ta.coordinates = "station_lat"
    entry = coordinate("site", "site", "site", data_type="integer")
    result = check_coordinate_catalog(
        nc,
        catalog({"site": entry}),
        severities=FAMILIES,
        unstructured_latitude_longitude_for=("site",),
    )
    assert any("standard_name='longitude'" in msg for msg in messages(result))


def test_unrequested_horizontal_coordinates_are_reported_from_coordinates(nc):
    nc.createDimension("sample", 2)
    for role, name, units in (
        ("latitude", "lat", "degrees_north"),
        ("longitude", "lon", "degrees_east"),
    ):
        variable = nc.createVariable(name, "f8", ("sample",))
        variable.standard_name = role
        variable.units = units
    nc.createVariable("sector", "i4", ("sample",))
    data = nc.createVariable("ta", "f4", ("sample",))
    data.coordinates = "sector lat lon"

    results = check_coordinate_catalog(nc, catalog({}), severities=FAMILIES)

    associations = next(result for result in results if "COORD010" in result.name)
    assert len(associations.msgs) == 2
    assert any(
        "horizontal latitude coordinate 'lat'" in msg
        for msg in associations.msgs
    )
    assert any(
        "horizontal longitude coordinate 'lon'" in msg
        for msg in associations.msgs
    )
    assert not any("sector" in msg for msg in associations.msgs)


def test_zonal_output_reports_only_unrequested_longitude_association(nc):
    nc.createDimension("lat", 2)
    latitude = nc.createVariable("lat", "f8", ("lat",))
    latitude[:] = [-45.0, 45.0]
    latitude.axis = "Y"
    latitude.standard_name = "latitude"
    latitude.units = "degrees_north"
    longitude = nc.createVariable("lon", "f8", ("lat",))
    longitude.standard_name = "longitude"
    longitude.units = "degrees_east"
    data = nc.createVariable("ta", "f4", ("lat",))
    data.coordinates = "lat lon"
    cv = catalog(
        {
            "latitude": coordinate(
                "latitude",
                "generic_horizontal",
                "lat",
                axis="Y",
                cf_standard_name="latitude",
                units="degrees_north",
            )
        },
        dimensions=["latitude"],
    )

    results = check_coordinate_catalog(
        nc, cv, severities=FAMILIES, grid_topology="rectilinear"
    )

    associations = next(result for result in results if "COORD010" in result.name)
    assert len(associations.msgs) == 1
    assert "horizontal longitude coordinate 'lon'" in associations.msgs[0]


def test_site_output_allows_required_latitude_and_longitude_associations(nc):
    nc.createDimension("site", 2)
    data = nc.createVariable("ta", "f4", ("site",))
    for role, name, units in (
        ("latitude", "station_lat", "degrees_north"),
        ("longitude", "station_lon", "degrees_east"),
    ):
        variable = nc.createVariable(name, "f8", ("site",))
        variable.standard_name = role
        variable.units = units
    data.coordinates = "station_lat station_lon"
    entry = coordinate("site", "site", "site", data_type="integer")

    results = check_coordinate_catalog(
        nc,
        catalog({"site": entry}),
        severities=FAMILIES,
        unstructured_latitude_longitude_for=("site",),
    )

    associations = next(result for result in results if "COORD010" in result.name)
    assert associations.msgs == []


def test_unconfigured_site_type_does_not_require_auxiliary_latitude_longitude(nc):
    nc.createDimension("site", 2)
    nc.createVariable("ta", "f4", ("site",))
    entry = coordinate("site", "site", "site", data_type="integer")

    results = check_coordinate_catalog(
        nc, catalog({"site": entry}), severities=FAMILIES
    )

    associations = next(result for result in results if "COORD010" in result.name)
    assert associations.msgs == []


def test_climatology_rejects_regular_bounds_unless_climatology_names_them(nc):
    nc.createDimension("time", 2)
    nc.createDimension("bnds", 2)
    time = nc.createVariable("time", "f8", ("time",))
    time[:] = [15, 45]
    time.axis = "T"
    time.standard_name = "time"
    time.units = "days since 2000-01-01"
    time.calendar = "standard"
    time.climatology = "clim"
    time.bounds = "time_bnds"
    nc.createVariable("clim", "f8", ("time", "bnds"))[:] = [[0, 30], [30, 60]]
    nc.createVariable("time_bnds", "f8", ("time", "bnds"))[:] = [[0, 30], [30, 60]]
    nc.createVariable("ta", "f4", ("time",))
    entry = coordinate(
        "time2",
        "standard_1d",
        "time",
        axis="T",
        cf_standard_name="time",
        units="days since ?",
        stored_direction="increasing",
        bounds_required=True,
        is_climatology=True,
    )
    result = check_coordinate_catalog(
        nc, catalog({"time2": entry}), severities=FAMILIES
    )
    found = messages(result)
    assert any(
        "required that climatological time coordinate 'time' does not define a bounds attribute"
        in msg
        for msg in found
    )
    assert any(
        "required that climatological time coordinate 'time' does not define regular bounds variable"
        in msg
        for msg in found
    )


def test_regular_time_rejects_climatology_attribute(nc):
    nc.createDimension("time", 2)
    time = nc.createVariable("time", "f8", ("time",))
    time[:] = [0, 1]
    time.axis = "T"
    time.standard_name = "time"
    time.units = "days since 2000-01-01"
    time.calendar = "standard"
    time.climatology = "climatology_bnds"
    nc.createVariable("ta", "f4", ("time",))
    entry = coordinate(
        "time",
        "standard_1d",
        "time",
        axis="T",
        cf_standard_name="time",
        units="days since ?",
        is_climatology=False,
    )

    result = check_coordinate_catalog(
        nc, catalog({"time": entry}), severities=FAMILIES
    )
    bounds = next(item for item in result if "COORD008" in item.name)

    assert any(
        "regular time coordinate 'time' not to define a climatology attribute"
        in message
        for message in bounds.msgs
    )


def test_climatology_bounds_name_is_a_configurable_recommendation(nc):
    nc.createDimension("time", 2)
    nc.createDimension("bnds", 2)
    time = nc.createVariable("time", "f8", ("time",))
    time[:] = [15.0, 45.0]
    time.axis = "T"
    time.standard_name = "time"
    time.units = "days since 2000-01-01"
    time.calendar = "standard"
    time.climatology = "model_climatology"
    nc.createVariable("model_climatology", "f8", ("time", "bnds"))[:] = [
        [0.0, 30.0],
        [30.0, 60.0],
    ]
    nc.createVariable("ta", "f4", ("time",))
    entry = coordinate(
        "time_climatology",
        "standard_1d",
        "time",
        axis="T",
        cf_standard_name="time",
        units="days since ?",
        bounds_required=True,
        is_climatology=True,
    )

    result = check_coordinate_catalog(
        nc, catalog({"time_climatology": entry}), severities=FAMILIES
    )
    naming = next(item for item in result if "COORD009" in item.name)
    assert naming.weight == BaseCheck.MEDIUM
    assert any(
        "recommended climatology bounds name is 'climatology_bnds'" in msg
        for msg in naming.msgs
    )

    result = check_coordinate_catalog(
        nc,
        catalog({"time_climatology": entry}),
        severities=FAMILIES,
        climatology_bounds_name="model_climatology",
    )
    naming = next(item for item in result if "COORD009" in item.name)
    assert naming.value == (1, 1)


def test_cmip7_climatology_name_is_medium_but_trailing_bnds_is_high(nc):
    nc.createDimension("time", 2)
    nc.createDimension("nv", 2)
    time = nc.createVariable("time", "f8", ("time",))
    time[:] = [15.0, 45.0]
    time.axis = "T"
    time.standard_name = "time"
    time.units = "days since 2000-01-01"
    time.calendar = "standard"
    time.climatology = "model_climatology"
    nc.createVariable("model_climatology", "f8", ("time", "nv"))[:] = [
        [0.0, 30.0],
        [30.0, 60.0],
    ]
    nc.createVariable("ta", "f4", ("time",))
    entry = coordinate(
        "time_climatology",
        "standard_1d",
        "time",
        axis="T",
        cf_standard_name="time",
        units="days since ?",
        bounds_required=True,
        is_climatology=True,
    )

    result = check_coordinate_catalog(
        nc,
        catalog({"time_climatology": entry}),
        severities=CMIP7_NAMING_FAMILIES,
    )

    required = next(
        item
        for item in result
        if item.name == "[COORD009] Coordinate bounds naming"
    )
    recommended = next(
        item
        for item in result
        if item.name == "[COORD009] Coordinate bounds naming recommendations"
    )
    assert required.weight == BaseCheck.HIGH
    assert any("configured required name is 'bnds'" in msg for msg in required.msgs)
    assert recommended.weight == BaseCheck.MEDIUM
    assert any(
        "recommended climatology bounds name is 'climatology_bnds'" in msg
        for msg in recommended.msgs
    )


def grid_catalog():
    coordinates = {
        role: coordinate(
            role,
            "generic_horizontal",
            "lat" if role == "latitude" else "lon",
            axis="Y" if role == "latitude" else "X",
            cf_standard_name=role,
            units="degrees_north" if role == "latitude" else "degrees_east",
            bounds_required=True,
        )
        for role in ("longitude", "latitude")
    }
    grid_variables = {}
    for role in ("latitude", "longitude"):
        grid_variables[role] = {
            "id": role,
            "out_name": role,
            "data_type": "double",
            "cf_standard_name": role,
            "units": "degrees_north" if role == "latitude" else "degrees_east",
            "dimensions": ["longitude", "latitude"],
        }
        grid_variables[f"vertices_{role}"] = {
            "id": f"vertices_{role}",
            "out_name": f"vertices_{role}",
            "data_type": "double",
            "units": "degrees_north" if role == "latitude" else "degrees_east",
            "dimensions": ["vertices", "longitude", "latitude"],
        }
    axes = {
        "x": {
            "id": "x",
            "out_name": "x",
            "axis": "X",
            "data_type": "double",
            "cf_standard_name": "projection_x_coordinate",
            "units": "m",
        },
        "y": {
            "id": "y",
            "out_name": "y",
            "axis": "Y",
            "data_type": "double",
            "cf_standard_name": "projection_y_coordinate",
            "units": "m",
        },
        "x_deg": {
            "id": "x_deg",
            "out_name": "x",
            "axis": "X",
            "data_type": "double",
            "cf_standard_name": "projection_x_angular_coordinate",
            "units": "degrees",
        },
        "y_deg": {
            "id": "y_deg",
            "out_name": "y",
            "axis": "Y",
            "data_type": "double",
            "cf_standard_name": "projection_y_angular_coordinate",
            "units": "degrees",
        },
        "grid_longitude": {
            "id": "grid_longitude",
            "out_name": "rlon",
            "axis": "X",
            "data_type": "double",
            "cf_standard_name": "grid_longitude",
            "units": "degrees",
        },
        "grid_latitude": {
            "id": "grid_latitude",
            "out_name": "rlat",
            "axis": "Y",
            "data_type": "double",
            "cf_standard_name": "grid_latitude",
            "units": "degrees",
        },
        "i_index": {
            "id": "i_index",
            "out_name": "i",
            "data_type": "integer",
            "units": "1",
        },
        "j_index": {
            "id": "j_index",
            "out_name": "j",
            "data_type": "integer",
            "units": "1",
        },
    }
    return catalog(
        coordinates,
        dimensions=["longitude", "latitude"],
        grid_variables=grid_variables,
        grid_axes=axes,
    )


def _rectilinear_cell_count_file(nc):
    nc.createDimension("lat", 2)
    nc.createDimension("lon", 3)
    nc.createVariable("lat", "f8", ("lat",))
    nc.createVariable("lon", "f8", ("lon",))
    nc.createVariable("ta", "f4", ("lat", "lon"))


def _one_cell_rectilinear_file(nc, *, data_dimensions=("lat", "lon")):
    nc.createDimension("lat", 1)
    nc.createDimension("lon", 1)
    nc.createDimension("bnds", 2)
    latitude = nc.createVariable("lat", "f8", ("lat",))
    latitude[:] = [0.0]
    latitude.axis = "Y"
    latitude.standard_name = "latitude"
    latitude.units = "degrees_north"
    latitude.bounds = "lat_bnds"
    latitude_bounds = nc.createVariable("lat_bnds", "f8", ("lat", "bnds"))
    latitude_bounds[0, :] = np.asarray([-90.0, 90.0])
    longitude = nc.createVariable("lon", "f8", ("lon",))
    longitude[:] = [180.0]
    longitude.axis = "X"
    longitude.standard_name = "longitude"
    longitude.units = "degrees_east"
    longitude.bounds = "lon_bnds"
    longitude_bounds = nc.createVariable("lon_bnds", "f8", ("lon", "bnds"))
    longitude_bounds[0, :] = np.asarray([0.0, 360.0])
    return nc.createVariable("ta", "f4", data_dimensions)


def _g190_metadata():
    return {
        "id": "g190",
        "grid_type": {"id": "regular_latitude_longitude"},
        "region": {"drs_name": "glb"},
        "n_cells": 1,
    }


def _g190_results(nc, cv):
    root = Path(__file__).parents[1]
    topology_config = load_grid_topology_config(
        root / "plugins/cmip7/config/wcrp/mappings/grid_topology.toml"
    )
    return check_coordinate_catalog(
        nc,
        cv,
        severities={
            **FAMILIES,
            "grid_mapping_consistency": BaseCheck.MEDIUM,
            "grid_region_consistency": BaseCheck.MEDIUM,
            "grid_label_recommendation": BaseCheck.MEDIUM,
            "grid_cell_count_availability": BaseCheck.LOW,
            "grid_cell_count_consistency": BaseCheck.MEDIUM,
        },
        grid_topology="rectilinear",
        registered_grid_metadata=_g190_metadata(),
        grid_topology_config=topology_config,
    )


def test_g190_hxy_one_cell_coordinates_and_registered_cell_count_pass(nc):
    nc.horizontal_label = "hxy"
    nc.region = "glb"
    _one_cell_rectilinear_file(nc)

    cv = grid_catalog()
    for entry in cv.data_coordinates.values():
        entry["stored_direction"] = "increasing"
    results = _g190_results(nc, cv)
    failures = [result for result in results if result.msgs]

    assert failures == []
    direction = next(result for result in results if "COORD005" in result.name)
    bounds = next(result for result in results if "COORD008" in result.name)
    cell_count = next(
        result for result in results if result.name.endswith("grid cell count")
    )
    assert direction.value == (1, 1)
    assert bounds.value == (1, 1)
    assert cell_count.value == (1, 1)


def test_g190_hxy_scalar_coordinates_fail_structure_before_monotonicity(nc):
    nc.horizontal_label = "hxy"
    nc.region = "glb"
    for name, axis, standard_name, units in (
        ("lat", "Y", "latitude", "degrees_north"),
        ("lon", "X", "longitude", "degrees_east"),
    ):
        variable = nc.createVariable(name, "f8")
        variable.assignValue(0.0)
        variable.axis = axis
        variable.standard_name = standard_name
        variable.units = units
    nc.createVariable("ta", "f4").coordinates = "lat lon"

    results = _g190_results(nc, grid_catalog())
    grid = next(result for result in results if result.name.endswith("coordinates"))
    direction = next(result for result in results if "COORD005" in result.name)

    assert grid.weight == BaseCheck.HIGH
    assert len(grid.msgs) == 2
    assert all("configured rectilinear grid" in message for message in grid.msgs)
    assert not direction.msgs


def test_g190_hm_recommends_canonical_registered_global_mean_grid(nc):
    nc.horizontal_label = "hm"
    nc.region = "glb"
    _one_cell_rectilinear_file(nc, data_dimensions=())

    results = _g190_results(nc, catalog({}, dimensions=()))
    failures = [result for result in results if result.msgs]

    assert len(failures) == 1
    assert failures[0].weight == BaseCheck.MEDIUM
    assert failures[0].msgs == [
        "The file uses grid_label='g190' for horizontal_label='hm' and "
        "region='glb'. Reusing the parent grid_label is permitted for this reduced output. "
        "It is, however, recommended to use the registered grid_label='g010'."
    ]


@pytest.mark.parametrize("actual", [None, "latitude_longitude"])
def test_registered_grid_mapping_accepts_omitted_or_matching_file_value(nc, actual):
    data = nc.createVariable("ta", "f4")
    if actual is not None:
        mapping = nc.createVariable("crs", "i4")
        mapping.grid_mapping_name = actual
        data.grid_mapping = "crs"
    findings = Findings({"grid_mapping_consistency": BaseCheck.MEDIUM})

    check_grid_mapping_consistency(
        findings,
        nc,
        data,
        {
            "id": "g100",
            "grid_mapping": {"id": "latitude_longitude"},
        },
    )

    assert findings.results()[0].value == (1, 1)


def test_registered_grid_mapping_rejects_conflicting_file_value(nc):
    data = nc.createVariable("ta", "f4")
    mapping = nc.createVariable("crs", "i4")
    mapping.grid_mapping_name = "rotated_latitude_longitude"
    data.grid_mapping = "crs"
    findings = Findings({"grid_mapping_consistency": BaseCheck.MEDIUM})

    check_grid_mapping_consistency(
        findings,
        nc,
        data,
        {
            "id": "g100",
            "grid_mapping": {"id": "latitude_longitude"},
        },
    )

    result = findings.results()[0]
    assert result.weight == BaseCheck.MEDIUM
    assert result.value == (0, 1)
    assert result.msgs == [
        (
            "File grid_mapping_name='rotated_latitude_longitude' is inconsistent "
            "with the registered grid_mapping='latitude_longitude' for registered "
            "grid 'g100'. Verify the intended grid definition and make the "
            "grid_mapping and grid_label selections consistent."
        )
    ]


@pytest.mark.parametrize(
    ("actual", "registered"),
    [
        (None, {"drs_name": "glb"}),
        ("glb", None),
        ("glb", {"id": "global"}),
        ("glb", {"drs_name": "glb"}),
    ],
)
def test_registered_grid_region_accepts_matching_or_unavailable_values(
    nc, actual, registered
):
    if actual is not None:
        nc.region = actual
    findings = Findings({"grid_region_consistency": BaseCheck.MEDIUM})

    check_grid_region_consistency(
        findings,
        nc,
        {"id": "g100", "region": registered},
    )

    result = findings.results()[0]
    assert result.weight == BaseCheck.MEDIUM
    assert result.value == (1, 1)
    assert not result.msgs


@pytest.mark.parametrize("label,dimensions,reduced", [
    ("hm", ("time",), True),
    ("hy", ("latitude", "time"), True),
    ("hyb", ("latitude", "basin", "time"), True),
    ("ht", ("gridlatitude", "basin", "time"), True),
    ("hs", ("site", "time"), True),
    ("ht", ("oline", "time"), True),
    ("hxy", ("longitude", "latitude", "time"), False),
])
@pytest.mark.parametrize("severity,word", [(BaseCheck.MEDIUM, "recommended"), (BaseCheck.HIGH, "required"), (BaseCheck.LOW, "alternative")])
def test_grid_region_guidance_acknowledges_parent_labels(nc, label, dimensions, reduced, severity, word):
    nc.region = "nh"
    nc.horizontal_label = label
    config = load_grid_topology_config(
        Path(__file__).parents[1] / "plugins/cmip7/config/wcrp/mappings/grid_topology.toml"
    )
    findings = Findings({"grid_region_consistency": severity})
    check_grid_region_consistency(
        findings, nc, {"id": "parent", "region": {"drs_name": "glb"}},
        catalog=catalog({}, dimensions=dimensions), grid_topology_config=config,
    )
    result = findings.results()[0]
    assert result.weight == severity
    assert len(result.msgs) == 1
    assert ("Reusing the parent grid_label is permitted" in result.msgs[0]) is (reduced and severity != BaseCheck.HIGH)
    if reduced:
        assert word in result.msgs[0]
    else:
        assert "make the region and grid_label selections consistent" in result.msgs[0]


@pytest.mark.parametrize("family,action", [
    ("grid_label_recommendation", "use the registered grid_label='g010'"),
    ("grid_label_recommendation", "register and/or use a grid_label with grid_type='basin_by_latitude'"),
    ("grid_label_recommendation", "register and/or use a grid_label with grid_type='regular_latitude_longitude'"),
    ("grid_cell_count_consistency", "register or select a separate grid_label describing the reduced output"),
    ("grid_region_consistency", "register or select a grid_label describing the output region"),
])
@pytest.mark.parametrize("severity", [BaseCheck.HIGH, BaseCheck.MEDIUM, BaseCheck.LOW])
def test_reduced_grid_guidance_respects_each_result_severity(family, action, severity):
    message = _reduced_grid_guidance(Findings({family: severity}), family, action)
    assert action in message
    assert ("permitted" in message) is (severity != BaseCheck.HIGH)
    assert ("required" in message) is (severity == BaseCheck.HIGH)
    assert ("however, recommended" in message) is (severity == BaseCheck.MEDIUM)
    assert ("An alternative" in message) is (severity == BaseCheck.LOW)


def test_registered_grid_region_rejects_conflicting_file_value(nc):
    nc.region = "nh"
    findings = Findings({"grid_region_consistency": BaseCheck.MEDIUM})

    check_grid_region_consistency(
        findings,
        nc,
        {
            "id": "g010",
            "region": {"id": "global", "drs_name": "glb"},
        },
    )

    result = findings.results()[0]
    assert result.weight == BaseCheck.MEDIUM
    assert result.value == (0, 1)
    assert result.msgs == [
        (
            "File region='nh' is inconsistent with the registered grid "
            "region='glb' for registered grid 'g010'. Verify the intended "
            "output region and make the region and grid_label selections "
            "consistent."
        )
    ]


def _cell_count_results(
    nc, metadata, *, cv=None, topology="rectilinear", topology_config=None
):
    return check_coordinate_catalog(
        nc,
        cv or grid_catalog(),
        severities={
            "grid": BaseCheck.HIGH,
            "grid_cell_count_availability": BaseCheck.LOW,
            "grid_cell_count_consistency": BaseCheck.MEDIUM,
        },
        grid_topology=topology,
        registered_grid_metadata=metadata,
        grid_topology_config=topology_config,
    )


def test_missing_registered_grid_cell_count_uses_availability_severity(nc):
    _rectilinear_cell_count_file(nc)

    results = _cell_count_results(nc, {"id": "g100", "n_cells": None})

    availability = next(
        result for result in results if "cell-count metadata" in result.name
    )
    consistency = next(
        result for result in results if result.name.endswith("grid cell count")
    )
    assert availability.weight == BaseCheck.LOW
    assert availability.value == (0, 1)
    assert "does not define n_cells" in availability.msgs[0]
    assert consistency.weight == BaseCheck.MEDIUM
    assert consistency.value == (1, 1)
    assert consistency.msgs == []


@pytest.mark.parametrize(("registered", "passes"), [(6, True), (12, False)])
def test_registered_grid_cell_count_uses_rectilinear_dimensions(
    nc, registered, passes
):
    _rectilinear_cell_count_file(nc)

    results = _cell_count_results(
        nc, {"id": "g100", "n_cells": registered}
    )

    consistency = next(
        result for result in results if result.name.endswith("grid cell count")
    )
    assert consistency.value == ((1, 1) if passes else (0, 1))
    if not passes:
        assert "defines n_cells=12" in consistency.msgs[0]
        assert "contain 6 cells" in consistency.msgs[0]
        assert "register and/or use an appropriate grid_label" in consistency.msgs[0]


@pytest.mark.parametrize(
    ("horizontal_label", "region", "reduced"),
    [
        ("hm", "glb", True),
        ("hy", "glb", True),
        ("hxy", "glb", False),
    ],
)
def test_grid_cell_count_guidance_uses_configured_horizontal_layout(
    nc, horizontal_label, region, reduced
):
    _rectilinear_cell_count_file(nc)
    nc.horizontal_label = horizontal_label
    nc.region = region
    root = Path(__file__).parents[1]
    topology_config = load_grid_topology_config(
        root / "plugins/cmip7/config/wcrp/mappings/grid_topology.toml"
    )

    results = _cell_count_results(
        nc,
        {"id": "parent_grid", "n_cells": 12},
        topology_config=topology_config,
    )

    consistency = next(
        result for result in results if result.name.endswith("grid cell count")
    )
    message = consistency.msgs[0]
    assert "register and/or use an appropriate grid_label" in message
    assert ("For reduced spatial output" in message) is reduced
    assert ("Reusing the parent grid_label is permitted" in message) is reduced
    if reduced:
        assert "recommended to register or select a separate grid_label describing the reduced output" in message


@pytest.mark.parametrize(
    ("dimensions", "declared", "region", "expected"),
    [
        (("site", "time"), "hs", "glb", "g013"),
        (("oline", "time"), "ht", "glb", "g014"),
        (("siline", "time"), "hxy", "glb", "g014"),
        (("time",), "hm", "glb", "g010"),
        (("time",), "hm", "nh", "g011"),
        (("time",), "hm", "sh", "g012"),
    ],
)
def test_special_layout_recommends_grid_label_without_cell_count(
    nc, dimensions, declared, region, expected
):
    nc.horizontal_label = declared
    nc.region = region
    root = Path(__file__).parents[1]
    config = load_grid_topology_config(
        root / "plugins/cmip7/config/wcrp/mappings/grid_topology.toml"
    )
    findings = Findings({"grid_label_recommendation": BaseCheck.MEDIUM})

    check_grid_label_recommendation(
        findings,
        nc,
        catalog({}, dimensions=dimensions),
        {"id": "parent_grid", "n_cells": None},
        config,
    )

    result = findings.results()[0]
    assert result.value == (0, 1)
    assert f"registered grid_label='{expected}'" in result.msgs[0]
    assert "Reusing the parent grid_label is permitted" in result.msgs[0]


def test_configured_alternative_grid_label_suppresses_canonical_recommendation(
    nc, tmp_path
):
    config_path = tmp_path / "grid_topology.toml"
    config_path.write_text(
        "[grid_label_recommendation.horizontal_label_and_region]\n"
        '"hm|glb" = "g010"\n'
        "[grid_label_recommendation.accepted_horizontal_label_and_region]\n"
        '"hm|glb" = ["g190"]\n',
        encoding="utf-8",
    )
    config = load_grid_topology_config(config_path)
    assert config.accepted_grid_labels_by_horizontal_label_and_region == {
        ("hm", "glb"): frozenset({"g190"})
    }
    nc.horizontal_label = "hm"
    nc.region = "glb"

    accepted = Findings({"grid_label_recommendation": BaseCheck.MEDIUM})
    check_grid_label_recommendation(
        accepted,
        nc,
        catalog({}, dimensions=("time",)),
        {"id": "g190"},
        config,
    )
    assert accepted.results()[0].value == (1, 1)

    unlisted = Findings({"grid_label_recommendation": BaseCheck.MEDIUM})
    check_grid_label_recommendation(
        unlisted,
        nc,
        catalog({}, dimensions=("time",)),
        {"id": "g191"},
        config,
    )
    assert unlisted.results()[0].value == (0, 1)
    assert "registered grid_label='g010'" in unlisted.results()[0].msgs[0]


@pytest.mark.parametrize(
    ("dimensions", "horizontal_label", "region", "grid_label"),
    [
        (("time",), "hm", "glb", "g010"),
        (("time",), "hm", "nh", "g011"),
        (("time",), "hm", "sh", "g012"),
        (("site", "time"), "hs", "glb", "g013"),
        (("oline", "time"), "ht", "glb", "g014"),
    ],
)
def test_special_grid_recommendations_agree_with_registered_regions(
    nc, dimensions, horizontal_label, region, grid_label
):
    nc.horizontal_label = horizontal_label
    nc.region = region
    root = Path(__file__).parents[1]
    config = load_grid_topology_config(
        root / "plugins/cmip7/config/wcrp/mappings/grid_topology.toml"
    )
    findings = Findings(
        {
            "grid_label_recommendation": BaseCheck.MEDIUM,
            "grid_region_consistency": BaseCheck.MEDIUM,
        }
    )
    metadata = {
        "id": grid_label,
        "region": {"drs_name": region},
    }

    check_grid_label_recommendation(
        findings,
        nc,
        catalog({}, dimensions=dimensions),
        metadata,
        config,
    )
    check_grid_region_consistency(findings, nc, metadata)

    assert all(result.value == (1, 1) for result in findings.results())
    assert all(not result.msgs for result in findings.results())


def test_special_grid_recommendation_and_region_findings_are_consistent(nc):
    nc.horizontal_label = "hm"
    nc.region = "nh"
    root = Path(__file__).parents[1]
    config = load_grid_topology_config(
        root / "plugins/cmip7/config/wcrp/mappings/grid_topology.toml"
    )
    findings = Findings(
        {
            "grid_label_recommendation": BaseCheck.MEDIUM,
            "grid_region_consistency": BaseCheck.MEDIUM,
        }
    )
    metadata = {
        "id": "g010",
        "region": {"id": "global", "drs_name": "glb"},
    }

    check_grid_label_recommendation(
        findings,
        nc,
        catalog({}, dimensions=("time",)),
        metadata,
        config,
    )
    check_grid_region_consistency(findings, nc, metadata)

    messages = [message for result in findings.results() for message in result.msgs]
    assert any("registered grid_label='g011'" in message for message in messages)
    assert any("registered grid region='glb'" in message for message in messages)
    assert all("'nh'" in message or "g011" in message for message in messages)


def test_basin_layout_does_not_inherit_false_ht_grid_recommendation(nc):
    nc.horizontal_label = "ht"
    nc.region = "glb"
    root = Path(__file__).parents[1]
    config = load_grid_topology_config(
        root / "plugins/cmip7/config/wcrp/mappings/grid_topology.toml"
    )
    findings = Findings({"grid_label_recommendation": BaseCheck.MEDIUM})

    check_grid_label_recommendation(
        findings,
        nc,
        catalog(
            {}, dimensions=("gridlatitude", "olevel", "basin", "time")
        ),
        {
            "id": "basin_grid",
            "grid_type": {"id": "basin_by_latitude"},
            "n_cells": None,
        },
        config,
    )

    result = findings.results()[0]
    assert result.value == (1, 1)
    assert not result.msgs


@pytest.mark.parametrize(
    ("axis", "declared_label", "expected_label"),
    [
        ("latitude", "hyb", "hyb"),
        ("gridlatitude", "ht", "ht"),
    ],
)
def test_basin_layout_recommends_basin_by_latitude_grid_type(
    nc, axis, declared_label, expected_label
):
    nc.horizontal_label = declared_label
    nc.region = "glb"
    root = Path(__file__).parents[1]
    config = load_grid_topology_config(
        root / "plugins/cmip7/config/wcrp/mappings/grid_topology.toml"
    )
    findings = Findings({"grid_label_recommendation": BaseCheck.MEDIUM})

    check_grid_label_recommendation(
        findings,
        nc,
        catalog({}, dimensions=(axis, "olevel", "basin", "time")),
        {
            "id": "parent_grid",
            "grid_type": {"id": "regular_latitude_longitude"},
            "n_cells": None,
        },
        config,
    )

    result = findings.results()[0]
    assert result.value == (0, 1)
    assert "registered grid_type='regular_latitude_longitude'" in result.msgs[0]
    assert f"horizontal_label='{expected_label}'" in result.msgs[0]
    assert "grid_type='basin_by_latitude'" in result.msgs[0]
    assert "Reusing the parent grid_label is permitted for this reduced output." in result.msgs[0]
    assert "g014" not in result.msgs[0]


@pytest.mark.parametrize(
    ("grid_type", "expected_failures"),
    [("regular_latitude_longitude", 0), ("tripolar", 1)],
)
def test_zonal_mean_recommends_regular_latitude_longitude_grid_type(
    nc, grid_type, expected_failures
):
    nc.horizontal_label = "hy"
    nc.region = "glb"
    root = Path(__file__).parents[1]
    config = load_grid_topology_config(
        root / "plugins/cmip7/config/wcrp/mappings/grid_topology.toml"
    )
    findings = Findings({"grid_label_recommendation": BaseCheck.MEDIUM})

    check_grid_label_recommendation(
        findings,
        nc,
        catalog({}, dimensions=("latitude", "time")),
        {
            "id": "zonal_grid",
            "grid_type": {"id": grid_type},
            "n_cells": None,
        },
        config,
    )

    result = findings.results()[0]
    assert result.value == (1 - expected_failures, 1)
    if expected_failures:
        assert "horizontal_label='hy'" in result.msgs[0]
        assert "grid_type='regular_latitude_longitude'" in result.msgs[0]
        assert "Reusing the parent grid_label is permitted" in result.msgs[0]
    else:
        assert not result.msgs


@pytest.mark.parametrize(
    "dimensions",
    [
        ("site", "time"),
        ("oline", "time"),
        ("siline", "time"),
        ("gridlatitude", "basin", "time"),
        ("time",),
    ],
)
def test_non_latitude_longitude_layout_skips_grid_cell_count(nc, dimensions):
    findings = Findings(
        {
            "grid_cell_count_availability": BaseCheck.LOW,
            "grid_cell_count_consistency": BaseCheck.MEDIUM,
        }
    )

    check_grid_cell_count(
        findings,
        nc,
        catalog({}, dimensions=dimensions),
        None,
        topology=None,
        registered_grid_metadata={"id": "special_grid", "n_cells": None},
        grid_topology_config=None,
        allow_standard_name_fallback=False,
    )

    for result in findings.results():
        assert result.value == (1, 1)
        assert not result.msgs


@pytest.mark.parametrize(
    ("dimensions", "declared", "expected"),
    [
        (("oline", "time"), "ht", "ht"),
        (("siline", "time"), "hxy", "ht"),
        (("site", "time"), "hxy", "hs"),
        (("latitude", "basin", "time"), "ht", "hyb"),
        (("gridlatitude", "basin", "time"), "ht", "ht"),
        (("latitude", "time"), "hy", "hy"),
    ],
)
def test_grid_guidance_infers_transect_and_basin_layouts(
    dimensions, declared, expected
):
    cv = catalog({}, dimensions=dimensions)

    assert _horizontal_label_for_grid_guidance(cv, declared) == expected


@pytest.mark.parametrize(
    ("topology", "dimensions", "shape"),
    [
        ("curvilinear", ("y", "x"), (2, 3)),
        ("unstructured", ("cell",), (6,)),
    ],
)
def test_registered_grid_cell_count_uses_shared_auxiliary_dimensions(
    nc, topology, dimensions, shape
):
    for name, length in zip(dimensions, shape):
        nc.createDimension(name, length)
    for role in ("latitude", "longitude"):
        nc.createVariable(role, "f8", dimensions)
    nc.createVariable("ta", "f4", dimensions)

    results = _cell_count_results(
        nc,
        {"id": "registered_grid", "n_cells": 7},
        topology=topology,
    )

    consistency = next(
        result for result in results if result.name.endswith("grid cell count")
    )
    assert consistency.value == (0, 1)
    assert "contain 6 cells" in consistency.msgs[0]


def test_grid_cell_count_skips_after_structural_coordinate_failure(nc):
    nc.createDimension("lat", 2)
    nc.createDimension("lon", 3)
    nc.createVariable("lat", "f8", ("lat",))
    nc.createVariable("lon", "f8", ("lat", "lon"))
    nc.createVariable("ta", "f4", ("lat", "lon"))

    results = _cell_count_results(nc, {"id": "g100", "n_cells": 6})

    grid = next(result for result in results if result.name.endswith("coordinates"))
    consistency = next(
        result for result in results if result.name.endswith("grid cell count")
    )
    assert grid.value == (0, 1)
    assert consistency.value == (1, 1)
    assert not consistency.msgs


def test_grid_cell_count_skips_coordinates_not_used_by_data_variable(nc):
    for name, length in (("y", 2), ("x", 3), ("site", 4)):
        nc.createDimension(name, length)
    for role in ("latitude", "longitude"):
        variable = nc.createVariable(role, "f8", ("y", "x"))
        variable.standard_name = role
    nc.createVariable("ta", "f4", ("site",))

    results = _cell_count_results(
        nc,
        {"id": "registered_grid", "n_cells": 6},
        topology="curvilinear",
    )

    consistency = next(
        result for result in results if result.name.endswith("grid cell count")
    )
    assert consistency.value == (1, 1)
    assert not consistency.msgs


def test_rectilinear_label_on_2d_grid_reports_structure_and_cell_count_only(nc):
    for name, length in (("j", 2), ("i", 3), ("vertices", 4)):
        nc.createDimension(name, length)
    longitude = nc.createVariable("longitude", "f8", ("j", "i"))
    longitude.standard_name = "longitude"
    longitude.units = "degrees_east"
    longitude[:] = [[-180.0, -60.0, 60.0], [-179.0, -59.0, 61.0]]
    latitude = nc.createVariable("latitude", "f8", ("j", "i"))
    latitude.standard_name = "latitude"
    latitude.units = "degrees_north"
    latitude[:] = [[-60.0, -60.0, -60.0], [60.0, 60.0, 60.0]]
    data = nc.createVariable("ta", "f4", ("j", "i"))
    data.coordinates = "latitude longitude"

    results = check_coordinate_catalog(
        nc,
        grid_catalog(),
        severities={
            **FAMILIES,
            "grid_cell_count_consistency": BaseCheck.MEDIUM,
        },
        grid_topology="rectilinear",
        registered_grid_metadata={"id": "g190", "n_cells": 1},
    )

    grid = next(result for result in results if result.name.endswith("coordinates"))
    assert grid.value == (0, 4)
    assert any("configured rectilinear grid" in message for message in grid.msgs)
    for code in (
        "COORD002",
        "COORD003",
        "COORD004",
        "COORD005",
        "COORD006",
        "COORD008",
        "COORD009",
    ):
        result = next(result for result in results if code in result.name)
        assert result.value[0] == result.value[1], (code, result.msgs)
    consistency = next(
        result for result in results if result.name.endswith("grid cell count")
    )
    assert consistency.weight == BaseCheck.MEDIUM
    assert consistency.value == (0, 1)
    assert "defines n_cells=1" in consistency.msgs[0]
    assert "contain 6 cells" in consistency.msgs[0]


@pytest.mark.parametrize(
    ("topology", "dimensions", "shape", "expected_count"),
    [
        ("curvilinear", (("lat", 2), ("lon", 3)), None, 6),
        ("unstructured", (("j", 2), ("i", 3)), (2, 3), 6),
        ("curvilinear", (("cell", 3),), (3,), 3),
    ],
)
def test_wrong_registered_topology_stops_downstream_grid_checks(
    nc, topology, dimensions, shape, expected_count
):
    for name, length in dimensions:
        nc.createDimension(name, length)
    if shape is None:
        coordinate_specs = (
            ("latitude", "lat", ("lat",)),
            ("longitude", "lon", ("lon",)),
        )
        data_dimensions = ("lat", "lon")
    else:
        coordinate_specs = tuple(
            (role, role, tuple(name for name, _ in dimensions))
            for role in ("latitude", "longitude")
        )
        data_dimensions = tuple(name for name, _ in dimensions)

    for role, name, variable_dimensions in coordinate_specs:
        variable = nc.createVariable(name, "f4", variable_dimensions)
        variable.standard_name = role
        variable.units = "wrong_units"
        variable[:] = 999.0
    nc.createVariable("ta", "f4", data_dimensions)

    cv = grid_catalog()
    for role in ("latitude", "longitude"):
        cv.grid_variables[role].update(valid_min=0.0, valid_max=1.0)
    results = check_coordinate_catalog(
        nc,
        cv,
        severities={
            **FAMILIES,
            "grid_cell_count_consistency": BaseCheck.MEDIUM,
        },
        grid_topology=topology,
        registered_grid_metadata={"id": "wrong_grid", "n_cells": 99},
    )

    grid = next(result for result in results if result.name.endswith("coordinates"))
    assert grid.msgs
    assert all("for this grid topology" in message for message in grid.msgs)
    assert_coordinate_families_pass(
        results,
        "COORD002",
        "COORD003",
        "COORD004",
        "COORD005",
        "COORD006",
        "COORD008",
        "COORD009",
        "COORD010",
    )
    consistency = next(
        result for result in results if result.name.endswith("grid cell count")
    )
    assert consistency.value == (0, 1)
    assert f"contain {expected_count} cells" in consistency.msgs[0]


def test_one_wrong_auxiliary_rank_stops_the_complete_horizontal_pair(nc):
    nc.createDimension("cell", 3)
    nc.createDimension("other", 2)
    longitude = nc.createVariable("longitude", "f4", ("cell",))
    longitude.standard_name = "longitude"
    longitude.units = "wrong_units"
    longitude[:] = [999.0, 999.0, 999.0]
    latitude = nc.createVariable("latitude", "f8", ("cell", "other"))
    latitude.standard_name = "latitude"
    latitude.units = "degrees_north"
    nc.createVariable("ta", "f4", ("cell",))

    cv = grid_catalog()
    cv.grid_variables["longitude"].update(valid_min=0.0, valid_max=1.0)
    results = check_coordinate_catalog(
        nc, cv, severities=FAMILIES, grid_topology="unstructured"
    )

    grid = next(result for result in results if result.name.endswith("coordinates"))
    assert len(grid.msgs) == 1
    assert "'latitude' to be 1-D" in grid.msgs[0]
    assert_coordinate_families_pass(
        results,
        "COORD002",
        "COORD003",
        "COORD004",
        "COORD005",
        "COORD006",
        "COORD008",
        "COORD009",
        "COORD010",
    )


def test_missing_auxiliary_coordinate_stops_the_complete_horizontal_pair(nc):
    nc.createDimension("y", 2)
    nc.createDimension("x", 3)
    longitude = nc.createVariable("longitude", "f4", ("y", "x"))
    longitude.standard_name = "longitude"
    longitude.units = "wrong_units"
    longitude[:] = 999.0
    nc.createVariable("ta", "f4", ("y", "x"))

    cv = grid_catalog()
    cv.grid_variables["longitude"].update(valid_min=0.0, valid_max=1.0)
    results = check_coordinate_catalog(
        nc, cv, severities=FAMILIES, grid_topology="curvilinear"
    )

    grid = next(result for result in results if result.name.endswith("coordinates"))
    assert grid.msgs == [
        "The required horizontal coordinate(s) are absent: ['latitude']."
    ]
    assert_coordinate_families_pass(
        results,
        "COORD002",
        "COORD003",
        "COORD004",
        "COORD005",
        "COORD006",
        "COORD008",
        "COORD009",
        "COORD010",
    )


def test_mismatched_auxiliary_dimensions_stop_downstream_checks(nc):
    for name, length in (("y", 2), ("x", 3), ("row", 2), ("column", 3)):
        nc.createDimension(name, length)
    for role, dimensions in (
        ("latitude", ("y", "x")),
        ("longitude", ("row", "column")),
    ):
        variable = nc.createVariable(role, "f4", dimensions)
        variable.standard_name = role
        variable.units = "wrong_units"
        variable[:] = 999.0
    nc.createVariable("ta", "f4", ("y", "x", "row", "column"))

    results = check_coordinate_catalog(
        nc, grid_catalog(), severities=FAMILIES, grid_topology="curvilinear"
    )

    grid = next(result for result in results if result.name.endswith("coordinates"))
    assert len(grid.msgs) == 1
    assert "share identical dimensions" in grid.msgs[0]
    assert_coordinate_families_pass(
        results,
        "COORD002",
        "COORD003",
        "COORD004",
        "COORD005",
        "COORD006",
        "COORD008",
        "COORD009",
        "COORD010",
    )


def test_grid_mapping_conflict_remains_independent_of_topology_failure(nc):
    for name, length in (("y", 2), ("x", 3)):
        nc.createDimension(name, length)
    for role in ("latitude", "longitude"):
        variable = nc.createVariable(role, "f8", ("y", "x"))
        variable.standard_name = role
    mapping = nc.createVariable("crs", "i4")
    mapping.grid_mapping_name = "lambert_conformal_conic"
    data = nc.createVariable("ta", "f4", ("y", "x"))
    data.grid_mapping = "crs"

    results = check_coordinate_catalog(
        nc,
        grid_catalog(),
        severities={**FAMILIES, "grid_mapping_consistency": BaseCheck.MEDIUM},
        grid_topology="unstructured",
        registered_grid_metadata={
            "id": "registered_grid",
            "grid_mapping": "latitude_longitude",
        },
    )

    grid = next(result for result in results if result.name.endswith("coordinates"))
    mapping_result = next(
        result for result in results if result.name.endswith("grid mapping")
    )
    assert grid.msgs
    assert mapping_result.weight == BaseCheck.MEDIUM
    assert "lambert_conformal_conic" in mapping_result.msgs[0]
    assert "latitude_longitude" in mapping_result.msgs[0]
    assert_coordinate_families_pass(
        results,
        "COORD002",
        "COORD003",
        "COORD004",
        "COORD005",
        "COORD006",
        "COORD008",
        "COORD009",
        "COORD010",
    )


def test_zonal_mean_cell_count_uses_the_retained_latitude_dimension(nc):
    nc.createDimension("lat", 2)
    nc.createVariable("lat", "f8", ("lat",))
    nc.createVariable("ta", "f4", ("lat",))
    cv = catalog(
        {
            "latitude": coordinate(
                "latitude",
                "generic_horizontal",
                "lat",
                axis="Y",
                cf_standard_name="latitude",
                units="degrees_north",
            )
        },
        dimensions=["latitude"],
    )

    results = _cell_count_results(
        nc,
        {"id": "parent_grid", "n_cells": 100},
        cv=cv,
        topology="curvilinear",
    )

    consistency = next(
        result for result in results if result.name.endswith("grid cell count")
    )
    assert consistency.value == (0, 1)
    assert "contain 2 cells" in consistency.msgs[0]


def _basin_by_latitude_cell_count_case(nc, axis_identifier):
    axis_name = "lat" if axis_identifier == "latitude" else "rlat"
    nc.createDimension(axis_name, 4)
    nc.createDimension("basin", 3)
    nc.createDimension("strlen", 16)
    nc.createDimension("lev", 2)
    nc.createVariable(axis_name, "f8", (axis_name,))
    nc.createVariable("sector", "S1", ("basin", "strlen"))
    data_var = nc.createVariable("ta", "f4", (axis_name, "basin", "lev"))
    cv = catalog(
        {
            axis_identifier: coordinate(
                axis_identifier,
                "standard_1d",
                axis_name,
                cf_standard_name=(
                    "latitude"
                    if axis_identifier == "latitude"
                    else "grid_latitude"
                ),
            ),
            "basin": coordinate(
                "basin",
                "auxiliary",
                "basin",
                data_type="character",
                cf_standard_name="region",
            ),
        },
        dimensions=(axis_identifier, "olevel", "basin", "time"),
    )
    root = Path(__file__).parents[1]
    config = load_grid_topology_config(
        root / "plugins/cmip7/config/wcrp/mappings/grid_topology.toml"
    )
    return cv, data_var, config


@pytest.mark.parametrize("axis_identifier", ["latitude", "gridlatitude"])
@pytest.mark.parametrize("registered_count", [4, 12])
def test_basin_by_latitude_cell_count_accepts_axis_or_axis_times_basin(
    nc, axis_identifier, registered_count
):
    cv, data_var, config = _basin_by_latitude_cell_count_case(nc, axis_identifier)
    findings = Findings(
        {
            "grid_cell_count_availability": BaseCheck.LOW,
            "grid_cell_count_consistency": BaseCheck.MEDIUM,
        }
    )

    check_grid_cell_count(
        findings,
        nc,
        cv,
        data_var,
        topology=None,
        registered_grid_metadata={
            "id": "basin_grid",
            "grid_type": {"id": "basin_by_latitude"},
            "n_cells": registered_count,
        },
        grid_topology_config=config,
        allow_standard_name_fallback=False,
    )

    assert all(not result.msgs for result in findings.results())


def test_basin_by_latitude_cell_count_reports_neither_permitted_interpretation(nc):
    cv, data_var, config = _basin_by_latitude_cell_count_case(nc, "gridlatitude")
    findings = Findings(
        {
            "grid_cell_count_availability": BaseCheck.LOW,
            "grid_cell_count_consistency": BaseCheck.MEDIUM,
        }
    )

    check_grid_cell_count(
        findings,
        nc,
        cv,
        data_var,
        topology=None,
        registered_grid_metadata={
            "id": "basin_grid",
            "grid_type": {"id": "basin_by_latitude"},
            "n_cells": 10,
        },
        grid_topology_config=config,
        allow_standard_name_fallback=False,
    )

    consistency = next(
        result for result in findings.results() if result.name.endswith("grid cell count")
    )
    assert consistency.value == (0, 1)
    assert (
        "either 4 latitude-axis cells or 12 latitude-by-basin/sector positions"
        in consistency.msgs[0]
    )


def test_basin_by_latitude_missing_cell_count_remains_low_availability(nc):
    cv, data_var, config = _basin_by_latitude_cell_count_case(nc, "latitude")
    findings = Findings(
        {
            "grid_cell_count_availability": BaseCheck.LOW,
            "grid_cell_count_consistency": BaseCheck.MEDIUM,
        }
    )

    check_grid_cell_count(
        findings,
        nc,
        cv,
        data_var,
        topology=None,
        registered_grid_metadata={
            "id": "g262",
            "grid_type": {"id": "basin_by_latitude"},
            "n_cells": None,
        },
        grid_topology_config=config,
        allow_standard_name_fallback=False,
    )

    availability, consistency = findings.results()
    assert availability.weight == BaseCheck.LOW
    assert availability.value == (0, 1)
    assert "Registered grid 'g262' does not define n_cells" in availability.msgs[0]
    assert consistency.weight == BaseCheck.MEDIUM
    assert consistency.value == (1, 1)


@pytest.mark.parametrize("axis_identifier", ["latitude", "gridlatitude"])
def test_basin_layout_skips_cell_count_for_permitted_parent_grid_label(
    nc, axis_identifier
):
    cv, data_var, config = _basin_by_latitude_cell_count_case(
        nc, axis_identifier
    )
    findings = Findings(
        {
            "grid_cell_count_availability": BaseCheck.LOW,
            "grid_cell_count_consistency": BaseCheck.MEDIUM,
        }
    )

    check_grid_cell_count(
        findings,
        nc,
        cv,
        data_var,
        topology=None,
        registered_grid_metadata={
            "id": "parent_grid",
            "grid_type": {"id": "tripolar"},
            "n_cells": None,
        },
        grid_topology_config=config,
        allow_standard_name_fallback=False,
    )

    assert all(not result.msgs for result in findings.results())


def test_global_mean_skips_grid_cell_count(nc):
    nc.createVariable("ta", "f4")

    results = _cell_count_results(
        nc,
        {"id": "parent_grid", "n_cells": 100},
        cv=catalog({}),
        topology=None,
    )

    consistency = next(
        result for result in results if result.name.endswith("grid cell count")
    )
    assert consistency.value == (1, 1)
    assert not consistency.msgs


def test_reduced_gridlatitude_skips_grid_cell_count(nc):
    nc.createDimension("rlat", 2)
    nc.createVariable("rlat", "f8", ("rlat",))
    nc.createVariable("ta", "f4", ("rlat",))
    cv = catalog(
        {
            "gridlatitude": coordinate(
                "gridlatitude",
                "standard_1d",
                "rlat",
                axis="Y",
                cf_standard_name="grid_latitude",
                units="degrees",
            )
        },
        dimensions=["gridlatitude"],
    )

    results = _cell_count_results(
        nc,
        {"id": "parent_grid", "n_cells": 100},
        cv=cv,
        topology=None,
    )

    consistency = next(
        result for result in results if result.name.endswith("grid cell count")
    )
    assert consistency.value == (1, 1)
    assert not consistency.msgs


def test_grid_longitude_must_not_span_more_than_one_cycle(nc):
    nc.createDimension("cell", 2)
    longitude = nc.createVariable("longitude", "f8", ("cell",))
    findings = Findings({"valid_range": BaseCheck.HIGH})

    longitude[:] = [-180.0, 180.0003]
    check_single_longitude_cycle(findings, longitude, "longitude")
    assert findings.results()[0].value == (1, 1)

    longitude[:] = [-180.0, 180.001]
    findings = Findings({"valid_range": BaseCheck.HIGH})
    check_single_longitude_cycle(findings, longitude, "longitude")
    result = findings.results()[0]
    assert result.weight == BaseCheck.HIGH
    assert any("no more than one 360-degree cycle" in msg for msg in result.msgs)


def test_longitude_vertices_use_explicit_range_with_local_cell_allowance(
    nc, monkeypatch
):
    monkeypatch.setattr("checks.coordinate_checks.scanning.DEFAULT_TARGET_VALUES", 2)
    nc.createDimension("y", 1)
    nc.createDimension("x", 4)
    nc.createDimension("vertices", 4)
    latitude = nc.createVariable("latitude", "f8", ("y", "x"))
    latitude[:] = 0.0
    latitude.standard_name = "latitude"
    latitude.units = "degrees_north"
    latitude.bounds = "vertices_latitude"
    longitude = nc.createVariable("longitude", "f8", ("y", "x"))
    longitude[:] = [[1.0, 4.0, 7.0, 10.0]]
    longitude.standard_name = "longitude"
    longitude.units = "degrees_east"
    longitude.bounds = "vertices_longitude"
    latitude_vertices = nc.createVariable(
        "vertices_latitude", "f8", ("y", "x", "vertices")
    )
    latitude_vertices[:] = 0.0
    vertices = nc.createVariable(
        "vertices_longitude", "f8", ("y", "x", "vertices")
    )
    vertices[:] = [
        [
            [-0.5, -0.5, 2.5, 2.5],
            [2.5, 2.5, 5.5, 5.5],
            [5.5, 5.5, 8.5, 8.5],
            [8.5, 8.5, 11.5, 11.5],
        ]
    ]
    data = nc.createVariable("ta", "f4", ("y", "x"))
    data.coordinates = "latitude longitude"
    cv = grid_catalog()
    cv.grid_variables["latitude"].update(valid_min=-90.0, valid_max=90.0)
    cv.grid_variables["longitude"].update(valid_min=0.0, valid_max=10.0)
    cv.grid_variables["vertices_latitude"].update(
        valid_min=-90.0, valid_max=90.0
    )
    cv.grid_variables["vertices_longitude"].update(valid_min=0.0, valid_max=10.0)

    result = check_coordinate_catalog(
        nc, cv, severities=FAMILIES, grid_topology="curvilinear"
    )
    assert next(
        item for item in result if "Grid-latitude valid range" in item.name
    ).value == (1, 1)
    assert next(
        item for item in result if "Grid-longitude valid range" in item.name
    ).value == (1, 1)
    assert next(
        item for item in result if "Grid-longitude single cycle" in item.name
    ).value == (1, 1)

    latitude[0, 1:3] = [91.0, 92.0]
    severities = {**FAMILIES, "grid_latitude_valid_range": BaseCheck.MEDIUM}
    result = check_coordinate_catalog(
        nc, cv, severities=severities, grid_topology="curvilinear"
    )
    latitude_range = next(
        item for item in result if "Grid-latitude valid range" in item.name
    )
    assert any(
        "'latitude': 2 of 4 grid cells have values above the recommended "
        "valid_max=90.0" in message
        and "Highest value: 92.0 at index (0, 2)" in message
        for message in latitude_range.msgs
    )
    latitude[0, 1:3] = 0.0

    longitude[0, 1] = 13.0
    longitude[0, 3] = 14.0
    severities = {**FAMILIES, "grid_longitude_valid_range": BaseCheck.MEDIUM}
    result = check_coordinate_catalog(
        nc, cv, severities=severities, grid_topology="curvilinear"
    )
    longitude_range = next(
        item for item in result if "Grid-longitude valid range" in item.name
    )
    assert any(
        "'longitude': 2 of 4 grid cells have values above the recommended "
        "valid_max=10.0" in message
        and "Highest value: 14.0 at index (0, 3)" in message
        for message in longitude_range.msgs
    )
    longitude[:] = [[1.0, 4.0, 7.0, 10.0]]

    latitude_vertices[0, 0, 0] = 90.01
    latitude_vertices[0, 2, 0] = 91.0
    severities = {**FAMILIES, "grid_latitude_valid_range": BaseCheck.MEDIUM}
    result = check_coordinate_catalog(
        nc, cv, severities=severities, grid_topology="curvilinear"
    )
    latitude_range = next(
        item for item in result if "Grid-latitude valid range" in item.name
    )
    assert latitude_range.weight == BaseCheck.MEDIUM
    assert any(
        "'vertices_latitude': 2 of 4 grid cells have at least one vertex above "
        "the recommended valid_max=90.0" in message
        and "Highest value 91.0 in cell vertices [91.0, 0.0, 0.0, 0.0] "
        "at index (0, 2)" in message
        for message in latitude_range.msgs
    )
    latitude_vertices[0, 0, 0] = 0.0
    latitude_vertices[0, 2, 0] = 0.0

    vertices[0, -1, :] = [8.5, 8.5, 100.0, 100.0]
    result = check_coordinate_catalog(
        nc, cv, severities=FAMILIES, grid_topology="curvilinear"
    )
    assert next(
        item for item in result if "Grid-longitude valid range" in item.name
    ).value == (1, 1)

    vertices[0, -2, :] = 13.0
    vertices[0, -1, :] = 14.0
    severities = {**FAMILIES, "grid_longitude_valid_range": BaseCheck.MEDIUM}
    result = check_coordinate_catalog(
        nc, cv, severities=severities, grid_topology="curvilinear"
    )
    valid_range = next(
        item for item in result if "Grid-longitude valid range" in item.name
    )
    assert valid_range.weight == BaseCheck.MEDIUM
    assert any(
        "'vertices_longitude': 2 of 4 grid cells have at least one vertex above "
        "the recommended valid_max=10.0" in message
        and "that cell's circular longitude width=0.0" in message
        and "Highest value 14.0 in cell vertices [14.0, 14.0, 14.0, 14.0] "
        "at index (0, 3)" in message
        for message in valid_range.msgs
    )

    vertices[:] = [
        [
            [-0.5, -0.5, 2.5, 2.5],
            [2.5, 2.5, 5.5, 5.5],
            [5.5, 5.5, 8.5, 8.5],
            [8.5, 8.5, 11.5, 11.5],
        ]
    ]
    longitude[:] = [[-180.0, -60.0, 60.0, 180.001]]
    cv.grid_variables["longitude"].update(valid_min=-180.0, valid_max=360.0)
    severities = {**FAMILIES, "grid_longitude_single_cycle": BaseCheck.MEDIUM}
    result = check_coordinate_catalog(
        nc, cv, severities=severities, grid_topology="curvilinear"
    )
    single_cycle = next(
        item for item in result if "Grid-longitude single cycle" in item.name
    )
    assert single_cycle.weight == BaseCheck.MEDIUM
    assert any(
        "recommended to span no more than one 360-degree cycle" in message
        for message in single_cycle.msgs
    )


def test_curvilinear_grid_uses_esgvoc_grid_variables_axes_and_vertices(nc):
    nc.createDimension("y", 2)
    nc.createDimension("x", 3)
    nc.createDimension("vertices", 4)
    for name, axis, standard in (
        ("x", "X", "projection_x_coordinate"),
        ("y", "Y", "projection_y_coordinate"),
    ):
        var = nc.createVariable(name, "f8", (name,))
        var.axis = axis
        var.standard_name = standard
        var.units = "m"
        var[:] = np.arange(len(nc.dimensions[name]), dtype="float64")
    for role, units in (("latitude", "degrees_north"), ("longitude", "degrees_east")):
        var = nc.createVariable(role, "f8", ("y", "x"))
        var[:] = 0.0
        var.standard_name = role
        var.units = units
        var.bounds = f"vertices_{role}"
        vertices = nc.createVariable(
            f"vertices_{role}", "f8", ("y", "x", "vertices")
        )
        vertices[:] = 0.0
    ta = nc.createVariable("ta", "f4", ("y", "x"))
    ta.coordinates = "latitude longitude"
    result = check_coordinate_catalog(
        nc, grid_catalog(), severities=FAMILIES, grid_topology="curvilinear"
    )
    assert messages(result) == []

    nc.variables["x"][:] = [0.0, 2.0, 1.0]
    result = check_coordinate_catalog(
        nc, grid_catalog(), severities=FAMILIES, grid_topology="curvilinear"
    )
    assert any(
        "'x' is not strictly monotonic (increasing or decreasing)" in msg
        for msg in messages(result)
    )


def test_valid_auxiliary_coordinates_still_require_data_associations(nc):
    nc.createDimension("y", 2)
    nc.createDimension("x", 3)
    nc.createDimension("vertices", 4)
    for role, units in (
        ("latitude", "degrees_north"),
        ("longitude", "degrees_east"),
    ):
        variable = nc.createVariable(role, "f8", ("y", "x"))
        variable.standard_name = role
        variable.units = units
        variable.bounds = f"vertices_{role}"
        nc.createVariable(
            f"vertices_{role}", "f8", ("y", "x", "vertices")
        )
    nc.createVariable("ta", "f4", ("y", "x"))

    results = check_coordinate_catalog(
        nc, grid_catalog(), severities=FAMILIES, grid_topology="curvilinear"
    )

    associations = next(result for result in results if "COORD010" in result.name)
    assert len(associations.msgs) == 2
    assert any("latitude coordinate 'latitude'" in msg for msg in associations.msgs)
    assert any("longitude coordinate 'longitude'" in msg for msg in associations.msgs)


def test_horizontal_standard_name_fallback_can_be_disabled(nc):
    nc.createDimension("y", 2)
    nc.createDimension("x", 3)
    nc.createDimension("vertices", 4)
    for role, name, units in (
        ("latitude", "lat", "degrees_north"),
        ("longitude", "lon", "degrees_east"),
    ):
        variable = nc.createVariable(name, "f8", ("y", "x"))
        variable.standard_name = role
        variable.units = units
        variable.bounds = f"vertices_{role}"
        nc.createVariable(f"vertices_{role}", "f8", ("y", "x", "vertices"))
    ta = nc.createVariable("ta", "f4", ("y", "x"))
    ta.coordinates = "lat lon"

    result = check_coordinate_catalog(
        nc, grid_catalog(), severities=FAMILIES, grid_topology="curvilinear"
    )
    assert sum("identified by standard_name" in msg for msg in messages(result)) == 2

    result = check_coordinate_catalog(
        nc,
        grid_catalog(),
        severities=FAMILIES,
        grid_topology="curvilinear",
        allow_standard_name_fallback=False,
    )
    found = messages(result)
    assert not any("identified by standard_name" in msg for msg in found)
    assert any(
        "required horizontal coordinate(s) are absent: ['longitude', 'latitude']"
        in msg
        for msg in found
    )
    assert_coordinate_families_pass(
        result,
        "COORD002",
        "COORD003",
        "COORD004",
        "COORD005",
        "COORD006",
        "COORD008",
        "COORD009",
        "COORD010",
    )


def test_rectilinear_grid_always_prefers_esgvoc_name(nc):
    nc.createDimension("lat", 2)
    nc.createDimension("lon", 3)
    nc.createDimension("bnds", 2)
    for role, name, alias, axis, units, data, bounds_data in (
        (
            "latitude",
            "lat",
            "latitude",
            "Y",
            "degrees_north",
            [-45, 45],
            [[-90, 0], [0, 90]],
        ),
        (
            "longitude",
            "lon",
            "longitude",
            "X",
            "degrees_east",
            [0, 120, 240],
            [[-60, 60], [60, 180], [180, 300]],
        ),
    ):
        variable = nc.createVariable(name, "f8", (name,))
        variable[:] = data
        variable.standard_name = role
        variable.axis = axis
        variable.units = units
        variable.bounds = f"{name}_bnds"
        nc.createVariable(f"{name}_bnds", "f8", (name, "bnds"))[:] = bounds_data
        fallback = nc.createVariable(alias, "f8", (name,))
        fallback.standard_name = role
    ta = nc.createVariable("ta", "f4", ("lat", "lon"))
    ta.coordinates = "latitude longitude"

    result = check_coordinate_catalog(
        nc, grid_catalog(), severities=FAMILIES, grid_topology="rectilinear"
    )

    assert not any("standard_name=" in msg for msg in messages(result))


@pytest.mark.parametrize(
    ("x_name", "y_name", "x_standard", "y_standard", "units", "dtype"),
    [
        (
            "x",
            "y",
            "projection_x_angular_coordinate",
            "projection_y_angular_coordinate",
            "degrees",
            "f8",
        ),
        ("i", "j", "", "", "1", "i4"),
    ],
)
def test_curvilinear_grid_accepts_angular_and_index_axes(
    nc, x_name, y_name, x_standard, y_standard, units, dtype
):
    nc.createDimension(y_name, 2)
    nc.createDimension(x_name, 3)
    nc.createDimension("vertices", 4)
    for name, axis, standard in (
        (x_name, "X", x_standard),
        (y_name, "Y", y_standard),
    ):
        variable = nc.createVariable(name, dtype, (name,))
        if standard:
            variable.axis = axis
            variable.standard_name = standard
        variable.units = units
        variable[:] = np.arange(len(nc.dimensions[name]), dtype=variable.dtype)
    for role, role_units in (
        ("latitude", "degrees_north"),
        ("longitude", "degrees_east"),
    ):
        variable = nc.createVariable(role, "f8", (y_name, x_name))
        variable[:] = 0.0
        variable.standard_name = role
        variable.units = role_units
        variable.bounds = f"vertices_{role}"
        vertices = nc.createVariable(
            f"vertices_{role}", "f8", (y_name, x_name, "vertices")
        )
        vertices[:] = 0.0
    ta = nc.createVariable("ta", "f4", (y_name, x_name))
    ta.coordinates = "latitude longitude"
    result = check_coordinate_catalog(
        nc, grid_catalog(), severities=FAMILIES, grid_topology="curvilinear"
    )
    assert messages(result) == []


def test_unstructured_grid_requires_shared_cell_dimension_and_vertices(nc):
    nc.createDimension("cell", 3)
    nc.createDimension("vertices", 4)
    for role, units in (
        ("latitude", "degrees_north"),
        ("longitude", "degrees_east"),
    ):
        variable = nc.createVariable(role, "f8", ("cell",))
        variable[:] = [0.0, 1.0, 2.0]
        variable.standard_name = role
        variable.units = units
        variable.bounds = f"vertices_{role}"
        vertices = nc.createVariable(
            f"vertices_{role}", "f8", ("cell", "vertices")
        )
        vertices[:] = np.zeros((3, 4))
    ta = nc.createVariable("ta", "f4", ("cell",))
    ta.coordinates = "latitude longitude"
    result = check_coordinate_catalog(
        nc, grid_catalog(), severities=FAMILIES, grid_topology="unstructured"
    )
    assert messages(result) == []


def test_unstructured_geometry_allows_void_cells_and_paired_vertex_padding(nc):
    nc.createDimension("cell", 4)
    nc.createDimension("vertices", 5)
    for role, units, values in (
        ("latitude", "degrees_north", [0.0, 0.0, 0.0, np.nan]),
        ("longitude", "degrees_east", [1.0, 9.0, 5.0, np.nan]),
    ):
        variable = nc.createVariable(
            role, "f8", ("cell",), fill_value=np.float64(1.0e20)
        )
        variable[:] = np.ma.masked_invalid(values)
        variable.standard_name = role
        variable.units = units
        variable.bounds = f"vertices_{role}"

    latitude_vertices = nc.createVariable(
        "vertices_latitude", "f8", ("cell", "vertices"), fill_value=1e20
    )
    latitude_vertices[:] = np.ma.masked_invalid(
        [
            [-1.0, 1.0, 1.0, -1.0, np.nan],
            [-1.0, 1.0, 0.0, np.nan, np.nan],
            [-1.0, 1.0, np.nan, np.nan, np.nan],
            [np.nan, np.nan, np.nan, np.nan, np.nan],
        ]
    )
    longitude_vertices = nc.createVariable(
        "vertices_longitude", "f8", ("cell", "vertices"), fill_value=1e20
    )
    longitude_vertices[:] = np.ma.masked_invalid(
        [
            [-0.5, -0.5, 2.5, 2.5, np.nan],
            [12.0, 12.0, 12.0, np.nan, np.nan],
            [4.0, 6.0, np.nan, np.nan, np.nan],
            [np.nan, np.nan, np.nan, np.nan, np.nan],
        ]
    )
    data = nc.createVariable("ta", "f4", ("cell",))
    data.coordinates = "latitude longitude"

    cv = grid_catalog()
    cv.grid_variables["latitude"].update(valid_min=-90.0, valid_max=90.0)
    cv.grid_variables["longitude"].update(valid_min=0.0, valid_max=10.0)
    cv.grid_variables["vertices_latitude"].update(
        valid_min=-90.0, valid_max=90.0
    )
    cv.grid_variables["vertices_longitude"].update(valid_min=0.0, valid_max=10.0)

    result = check_coordinate_catalog(
        nc, cv, severities=FAMILIES, grid_topology="unstructured"
    )
    valid_range = next(
        item for item in result if "Grid-longitude valid range" in item.name
    )
    assert not any(
        "missing or non-finite vertex values" in message
        for message in valid_range.msgs
    )
    assert any(
        "'vertices_longitude': 1 of 4 grid cells have at least one vertex above "
        "the required valid_max=10.0" in message
        and "Highest value 12.0" in message
        and "at index (1,)" in message
        for message in valid_range.msgs
    )
    missing = next(
        item
        for item in result
        if "Horizontal grid geometry completeness" in item.name
    )
    assert missing.weight == BaseCheck.HIGH
    assert len(missing.msgs) == 1
    assert "1 of 4 grid positions" in missing.msgs[0]
    assert "First incident at index (2,)" in missing.msgs[0]
    assert "2 of 5 vertex pairs are finite" in missing.msgs[0]
    assert not any("duplicate" in message.lower() for message in messages(result))
    grid = next(
        item for item in result if item.name.endswith("Horizontal grid coordinates")
    )
    assert grid.msgs == []

    for entry in cv.grid_variables.values():
        entry.pop("valid_min", None)
        entry.pop("valid_max", None)
    result_without_ranges = check_coordinate_catalog(
        nc, cv, severities=FAMILIES, grid_topology="unstructured"
    )
    missing_without_ranges = next(
        item
        for item in result_without_ranges
        if "Horizontal grid geometry completeness" in item.name
    )
    assert missing_without_ranges.msgs == missing.msgs
    grid_without_ranges = next(
        item
        for item in result_without_ranges
        if item.name.endswith("Horizontal grid coordinates")
    )
    assert grid_without_ranges.msgs == []


def test_curvilinear_geometry_allows_duplicates_but_rejects_partial_vertices(nc):
    nc.createDimension("y", 1)
    nc.createDimension("x", 2)
    nc.createDimension("vertices", 4)
    for role, units, values in (
        ("latitude", "degrees_north", [[0.0, 0.0]]),
        ("longitude", "degrees_east", [[0.0, 1.0]]),
    ):
        variable = nc.createVariable(role, "f8", ("y", "x"))
        variable[:] = np.asarray(values)
        variable.standard_name = role
        variable.units = units
        variable.bounds = f"vertices_{role}"

    latitude_vertices = nc.createVariable(
        "vertices_latitude", "f8", ("y", "x", "vertices"), fill_value=1e20
    )
    latitude_vertices[:] = [[[0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0]]]
    longitude_vertices = nc.createVariable(
        "vertices_longitude", "f8", ("y", "x", "vertices"), fill_value=1e20
    )
    longitude_vertices[:] = np.ma.masked_invalid(
        [[[0.0, 0.0, 0.0, 0.0], [1.0, 1.0, 1.0, np.nan]]]
    )
    data = nc.createVariable("ta", "f4", ("y", "x"))
    data.coordinates = "latitude longitude"

    cv = grid_catalog()
    for name in ("latitude", "vertices_latitude"):
        cv.grid_variables[name].update(valid_min=-90.0, valid_max=90.0)
    for name in ("longitude", "vertices_longitude"):
        cv.grid_variables[name].update(valid_min=0.0, valid_max=10.0)

    result = check_coordinate_catalog(
        nc, cv, severities=FAMILIES, grid_topology="curvilinear"
    )
    valid_range = next(
        item for item in result if "Grid-longitude valid range" in item.name
    )
    assert valid_range.msgs == []
    missing = next(
        item
        for item in result
        if "Horizontal grid geometry completeness" in item.name
    )
    assert missing.weight == BaseCheck.HIGH
    assert len(missing.msgs) == 1
    assert "1 of 2 grid positions" in missing.msgs[0]
    assert "First incident at index (0, 1)" in missing.msgs[0]
    assert "3 of 4 vertex pairs are finite" in missing.msgs[0]
    assert "1 vertex slots define only one" in missing.msgs[0]
    assert not any("duplicate" in message.lower() for message in messages(result))


def test_vertex_dimension_name_is_a_configurable_recommendation(nc):
    nc.createDimension("cell", 3)
    nc.createDimension("nv", 4)
    for role, units in (
        ("latitude", "degrees_north"),
        ("longitude", "degrees_east"),
    ):
        variable = nc.createVariable(role, "f8", ("cell",))
        variable[:] = 0.0
        variable.standard_name = role
        variable.units = units
        variable.bounds = f"vertices_{role}"
        nc.createVariable(f"vertices_{role}", "f8", ("cell", "nv"))
    ta = nc.createVariable("ta", "f4", ("cell",))
    ta.coordinates = "latitude longitude"

    result = check_coordinate_catalog(
        nc, grid_catalog(), severities=FAMILIES, grid_topology="unstructured"
    )
    naming = next(item for item in result if "COORD009" in item.name)
    assert naming.weight == BaseCheck.MEDIUM
    assert (
        len([msg for msg in naming.msgs if "recommended name is 'vertices'" in msg])
        == 2
    )

    result = check_coordinate_catalog(
        nc,
        grid_catalog(),
        severities=FAMILIES,
        grid_topology="unstructured",
        vertices_dimension_name="nv",
    )
    naming = next(item for item in result if "COORD009" in item.name)
    assert naming.value == (1, 1)


def test_cmip7_vertex_variable_name_is_high_but_dimension_name_is_medium(nc):
    nc.createDimension("cell", 3)
    nc.createDimension("nv", 4)
    for role, units in (
        ("latitude", "degrees_north"),
        ("longitude", "degrees_east"),
    ):
        variable = nc.createVariable(role, "f8", ("cell",))
        variable[:] = 0.0
        variable.standard_name = role
        variable.units = units
        declared = f"custom_{role}_vertices"
        variable.bounds = declared
        nc.createVariable(declared, "f8", ("cell", "nv"))
    ta = nc.createVariable("ta", "f4", ("cell",))
    ta.coordinates = "latitude longitude"

    result = check_coordinate_catalog(
        nc,
        grid_catalog(),
        severities=CMIP7_NAMING_FAMILIES,
        grid_topology="unstructured",
    )

    required = next(
        item
        for item in result
        if item.name == "[COORD009] Coordinate bounds naming"
    )
    recommended = next(
        item
        for item in result
        if item.name == "[COORD009] Coordinate bounds naming recommendations"
    )
    assert required.weight == BaseCheck.HIGH
    assert len([msg for msg in required.msgs if "required name" in msg]) == 2
    assert recommended.weight == BaseCheck.MEDIUM
    assert len([msg for msg in recommended.msgs if "recommended name" in msg]) == 2


def test_vertices_require_the_parent_coordinate_dimensions(nc):
    nc.createDimension("cell", 3)
    nc.createDimension("other", 3)
    nc.createDimension("vertices", 4)
    for role, units in (
        ("latitude", "degrees_north"),
        ("longitude", "degrees_east"),
    ):
        variable = nc.createVariable(role, "f8", ("cell",))
        variable.standard_name = role
        variable.units = units
        variable.bounds = f"vertices_{role}"
        dimension = "other" if role == "latitude" else "cell"
        vertices = nc.createVariable(
            f"vertices_{role}", "f8", (dimension, "vertices")
        )
        vertices[:] = 0.0
    ta = nc.createVariable("ta", "f4", ("cell",))
    ta.coordinates = "latitude longitude"

    result = check_coordinate_catalog(
        nc, grid_catalog(), severities=FAMILIES, grid_topology="unstructured"
    )
    grid = next(
        item for item in result if item.name.endswith("Horizontal grid coordinates")
    )
    assert grid.weight == BaseCheck.HIGH
    assert any(
        "required for vertex variable 'vertices_latitude' to have the coordinate dimensions ['cell']"
        in msg
        for msg in grid.msgs
    )


def test_malformed_vertices_stop_metadata_and_range_checks(nc):
    nc.createDimension("cell", 3)
    nc.createDimension("vertices", 4)
    for role, units in (
        ("latitude", "degrees_north"),
        ("longitude", "degrees_east"),
    ):
        variable = nc.createVariable(role, "f8", ("cell",))
        variable.standard_name = role
        variable.units = units
        variable.bounds = f"vertices_{role}"
        variable[:] = [0.0, 1.0, 2.0]
    nc.createVariable(
        "vertices_latitude", "f8", ("cell", "vertices")
    )[:] = 0.0
    longitude_vertices = nc.createVariable(
        "vertices_longitude", "f4", ("vertices", "cell")
    )
    longitude_vertices.units = "wrong_units"
    longitude_vertices[:] = 999.0
    data = nc.createVariable("ta", "f4", ("cell",))
    data.coordinates = "latitude longitude"

    cv = grid_catalog()
    cv.grid_variables["vertices_longitude"].update(
        valid_min=0.0, valid_max=360.0
    )
    results = check_coordinate_catalog(
        nc, cv, severities=FAMILIES, grid_topology="unstructured"
    )

    grid = next(result for result in results if result.name.endswith("coordinates"))
    assert len(grid.msgs) == 1
    assert "vertex variable 'vertices_longitude'" in grid.msgs[0]
    assert "['vertices', 'cell']" in grid.msgs[0]
    assert not any("storage type" in message for message in messages(results))
    assert_coordinate_families_pass(
        results, "COORD003", "COORD004", "COORD006", "COORD009"
    )


def test_curvilinear_grid_accepts_implicit_index_dimensions(nc):
    nc.createDimension("row", 2)
    nc.createDimension("column", 3)
    nc.createDimension("vertices", 4)
    for role, units in (
        ("latitude", "degrees_north"),
        ("longitude", "degrees_east"),
    ):
        variable = nc.createVariable(role, "f8", ("row", "column"))
        variable[:] = 0.0
        variable.standard_name = role
        variable.units = units
        variable.bounds = f"vertices_{role}"
        vertices = nc.createVariable(
            f"vertices_{role}", "f8", ("row", "column", "vertices")
        )
        vertices[:] = 0.0
    ta = nc.createVariable("ta", "f4", ("row", "column"))
    ta.coordinates = "latitude longitude"
    result = check_coordinate_catalog(
        nc, grid_catalog(), severities=FAMILIES, grid_topology="curvilinear"
    )
    assert messages(result) == []

    mapping = nc.createVariable("crs", "i4")
    mapping.grid_mapping_name = "latitude_longitude"
    ta.grid_mapping = "crs"
    result = check_coordinate_catalog(
        nc,
        grid_catalog(),
        severities=FAMILIES,
        grid_topology="curvilinear",
        require_explicit_grid_axes=True,
    )
    assert messages(result) == []


@pytest.mark.parametrize(
    ("mapping_name", "expected_axes"),
    [
        ("rotated_latitude_longitude", "rlon/rlat"),
        ("lambert_conformal_conic", "x/y"),
    ],
)
def test_projected_grid_can_require_explicit_native_axes(
    nc, mapping_name, expected_axes
):
    nc.createDimension("row", 2)
    nc.createDimension("column", 3)
    nc.createDimension("vertices", 4)
    for role, units in (
        ("latitude", "degrees_north"),
        ("longitude", "degrees_east"),
    ):
        variable = nc.createVariable(role, "f8", ("row", "column"))
        variable.standard_name = role
        variable.units = units
        variable.bounds = f"vertices_{role}"
        nc.createVariable(
            f"vertices_{role}", "f8", ("row", "column", "vertices")
        )
    mapping = nc.createVariable("crs", "i4")
    mapping.grid_mapping_name = mapping_name
    ta = nc.createVariable("ta", "f4", ("row", "column"))
    ta.coordinates = "latitude longitude"
    ta.grid_mapping = "crs"

    result = check_coordinate_catalog(
        nc,
        grid_catalog(),
        severities=FAMILIES,
        grid_topology="curvilinear",
        require_explicit_grid_axes=True,
    )

    assert any(
        expected_axes in message and "implicit integer indices" in message
        for message in messages(result)
    )


def test_rotated_grid_accepts_rlon_rlat_axis_pair(nc):
    nc.createDimension("rlat", 2)
    nc.createDimension("rlon", 3)
    nc.createDimension("vertices", 4)
    for name, axis, standard in (
        ("rlon", "X", "grid_longitude"),
        ("rlat", "Y", "grid_latitude"),
    ):
        variable = nc.createVariable(name, "f8", (name,))
        variable.axis = axis
        variable.standard_name = standard
        variable.units = "degrees"
        variable[:] = np.arange(len(nc.dimensions[name]), dtype="float64")
    for role, units in (
        ("latitude", "degrees_north"),
        ("longitude", "degrees_east"),
    ):
        variable = nc.createVariable(role, "f8", ("rlat", "rlon"))
        variable[:] = 0.0
        variable.standard_name = role
        variable.units = units
        variable.bounds = f"vertices_{role}"
        vertices = nc.createVariable(
            f"vertices_{role}", "f8", ("rlat", "rlon", "vertices")
        )
        vertices[:] = 0.0
    mapping = nc.createVariable("rotated_pole", "i4")
    mapping.grid_mapping_name = "rotated_latitude_longitude"
    ta = nc.createVariable("ta", "f4", ("rlat", "rlon"))
    ta.coordinates = "latitude longitude"
    ta.grid_mapping = "rotated_pole"
    result = check_coordinate_catalog(
        nc, grid_catalog(), severities=FAMILIES, grid_topology="curvilinear"
    )
    assert messages(result) == []


def test_rectilinear_grid_uses_generic_coordinate_records(nc):
    nc.createDimension("lat", 2)
    nc.createDimension("lon", 3)
    nc.createDimension("bnds", 2)
    for role, name, axis, units, data in (
        ("latitude", "lat", "Y", "degrees_north", [-45, 45]),
        ("longitude", "lon", "X", "degrees_east", [0, 120, 240]),
    ):
        variable = nc.createVariable(name, "f8", (name,))
        variable[:] = data
        variable.standard_name = role
        variable.axis = axis
        variable.units = units
        variable.bounds = f"{name}_bnds"
        bounds = nc.createVariable(f"{name}_bnds", "f8", (name, "bnds"))
        if role == "latitude":
            bounds[:] = [[-90, 0], [0, 90]]
        else:
            bounds[:] = [[-60, 60], [60, 180], [180, 300]]
    nc.createVariable("ta", "f4", ("lat", "lon"))
    result = check_coordinate_catalog(
        nc, grid_catalog(), severities=FAMILIES, grid_topology="rectilinear"
    )
    assert messages(result) == []


@pytest.mark.parametrize(
    ("topology", "resolution_error"),
    [
        ("curvilinear", None),
        ("unstructured", None),
        (None, "No topology metadata was available."),
    ],
)
def test_zonal_mean_uses_1d_latitude_without_prescribing_registered_grid_type(
    nc, topology, resolution_error
):
    nc.createDimension("lat", 2)
    latitude = nc.createVariable("lat", "f8", ("lat",))
    latitude[:] = [-45.0, 45.0]
    latitude.axis = "Y"
    latitude.standard_name = "latitude"
    latitude.units = "degrees_north"
    nc.createVariable("ta", "f4", ("lat",))
    zonal_catalog = catalog(
        {
            "latitude": coordinate(
                "latitude",
                "generic_horizontal",
                "lat",
                axis="Y",
                cf_standard_name="latitude",
                units="degrees_north",
            )
        },
        dimensions=["latitude"],
    )

    result = check_coordinate_catalog(
        nc, zonal_catalog, severities=FAMILIES, grid_topology="rectilinear"
    )
    assert messages(result) == []

    result = check_coordinate_catalog(
        nc,
        zonal_catalog,
        severities=FAMILIES,
        grid_topology=topology,
        grid_resolution_error=resolution_error,
    )

    recommendation = next(item for item in result if "COORD004" in item.name)
    assert recommendation.value == (1, 1)
    assert not recommendation.msgs
    grid = next(item for item in result if "COORD011" in item.name)
    assert grid.value == (1, 1)


def test_zonal_mean_with_2d_latitude_stops_at_rectilinear_structure(nc):
    nc.createDimension("y", 2)
    nc.createDimension("x", 3)
    latitude = nc.createVariable("latitude", "f4", ("y", "x"))
    latitude.standard_name = "latitude"
    latitude.units = "wrong_units"
    latitude[:] = 999.0
    nc.createVariable("ta", "f4", ("y", "x"))
    zonal_catalog = catalog(
        {
            "latitude": coordinate(
                "latitude",
                "generic_horizontal",
                "lat",
                axis="Y",
                cf_standard_name="latitude",
                units="degrees_north",
            )
        },
        dimensions=["latitude"],
    )

    results = check_coordinate_catalog(
        nc,
        zonal_catalog,
        severities=FAMILIES,
        grid_topology="curvilinear",
    )

    recommendation = next(result for result in results if "COORD004" in result.name)
    assert recommendation.value == (1, 1)
    assert not recommendation.msgs
    grid = next(result for result in results if result.name.endswith("coordinates"))
    assert any("configured rectilinear grid" in msg for msg in grid.msgs)
    assert_coordinate_families_pass(
        results,
        "COORD002",
        "COORD003",
        "COORD005",
        "COORD006",
        "COORD008",
        "COORD009",
        "COORD010",
    )


def test_gridlatitude_is_checked_as_ordinary_1d_without_grid_topology(nc):
    nc.createDimension("rlat", 2)
    nc.createDimension("j", 2)
    nc.createDimension("i", 3)
    grid_latitude = nc.createVariable("rlat", "f8", ("rlat",))
    grid_latitude[:] = [-1.0, 1.0]
    grid_latitude.axis = "Y"
    grid_latitude.standard_name = "grid_latitude"
    grid_latitude.units = "degrees"
    for role in ("latitude", "longitude"):
        stray = nc.createVariable(role, "f4", ("j", "i"))
        stray.standard_name = role
        stray.units = "wrong_units"
    nc.createVariable("ta", "f4", ("rlat",))
    reduced_catalog = catalog(
        {
            "gridlatitude": coordinate(
                "gridlatitude",
                "standard_1d",
                "rlat",
                axis="Y",
                cf_standard_name="grid_latitude",
                units="degrees",
                stored_direction="increasing",
            )
        },
        dimensions=["gridlatitude"],
    )

    result = check_coordinate_catalog(
        nc,
        reduced_catalog,
        severities=FAMILIES,
        grid_resolution_error="No grid topology was resolved.",
    )

    assert messages(result) == []


def test_global_mean_does_not_require_grid_topology(nc):
    nc.createDimension("j", 2)
    nc.createDimension("i", 3)
    for role in ("latitude", "longitude"):
        stray = nc.createVariable(role, "f4", ("j", "i"))
        stray.standard_name = role
        stray.units = "wrong_units"
    nc.createVariable("ta", "f4")

    result = check_coordinate_catalog(
        nc,
        catalog({}),
        severities=FAMILIES,
        grid_resolution_error="No grid topology was resolved.",
    )

    assert messages(result) == []


def test_rotated_mapping_requires_rlon_rlat_axis_pair(nc):
    nc.createDimension("y", 2)
    nc.createDimension("x", 3)
    nc.createDimension("vertices", 4)
    for name, axis, standard in (
        ("x", "X", "projection_x_coordinate"),
        ("y", "Y", "projection_y_coordinate"),
    ):
        variable = nc.createVariable(name, "f8", (name,))
        variable.axis = axis
        variable.standard_name = standard
        variable.units = "m"
    for role, units in (("latitude", "degrees_north"), ("longitude", "degrees_east")):
        variable = nc.createVariable(role, "f8", ("y", "x"))
        variable.standard_name = role
        variable.units = units
        variable.bounds = f"vertices_{role}"
        nc.createVariable(f"vertices_{role}", "f8", ("y", "x", "vertices"))
    mapping = nc.createVariable("rotated_pole", "i4")
    mapping.grid_mapping_name = "rotated_latitude_longitude"
    ta = nc.createVariable("ta", "f4", ("y", "x"))
    ta.coordinates = "latitude longitude"
    ta.grid_mapping = "rotated_pole"
    result = check_coordinate_catalog(
        nc, grid_catalog(), severities=FAMILIES, grid_topology="curvilinear"
    )
    assert any(
        "required axis pair for grid_mapping_name='rotated_latitude_longitude' "
        "is the grid_longitude/grid_latitude pair" in msg
        for msg in messages(result)
    )


def test_generic_vertical_is_selected_by_standard_name_and_validates_formula(nc):
    nc.createDimension("lev", 2)
    nc.createDimension("bnds", 2)
    lev = nc.createVariable("lev", "f8", ("lev",))
    lev[:] = [1.0, 0.5]
    lev.axis = "Z"
    lev.standard_name = "atmosphere_hybrid_sigma_pressure_coordinate"
    lev.units = "1"
    lev.positive = "down"
    lev.formula = "p = a*p0 + b*ps"
    lev.formula_terms = "p0: p0 a: a b: b ps: ps"
    lev.bounds = "lev_bnds"
    lev_bnds = nc.createVariable("lev_bnds", "f8", ("lev", "bnds"))
    lev_bnds[:] = [[1.2, 0.8], [0.8, 0.2]]
    lev_bnds.formula_terms = "p0: p0 a: a_bnds b: b_bnds ps: ps"
    nc.createVariable("p0", "f8")
    nc.createVariable("ps", "f8")
    nc.createVariable("a", "f8", ("lev",))
    nc.createVariable("b", "f8", ("lev",))
    nc.createVariable("a_bnds", "f8", ("lev", "bnds"))
    nc.createVariable("b_bnds", "f8", ("lev", "bnds"))
    nc.variables["p0"].assignValue(1000.0)
    nc.variables["ps"].assignValue(100000.0)
    nc.variables["a"][:] = [0.1, 0.05]
    nc.variables["b"][:] = [0.9, 0.45]
    for name in ("p0", "a", "b", "ps", "a_bnds", "b_bnds"):
        nc.variables[name].long_name = f"Formula term {name}"
    nc.createVariable("ta", "f4", ("lev",))

    generic = coordinate("alevel", "generic_vertical", "lev", axis="Z")
    level = {
        "id": "standard_hybrid_sigma",
        "generic_level_name": "alevel",
        "out_name": "lev",
        "axis": "Z",
        "data_type": "double",
        "cf_standard_name": "atmosphere_hybrid_sigma_pressure_coordinate",
        "units": "1",
        "positive": "down",
        "stored_direction": "decreasing",
        "bounds_required": True,
        "formula": "p = a*p0 + b*ps",
        "z_factors": ["p0", "a", "b", "ps"],
        "z_bounds_factors": ["p0", "a_bnds", "b_bnds", "ps"],
    }
    alternate_level = {
        **level,
        "id": "alternate_hybrid_sigma",
        "formula": "p = ap + b*ps",
        "z_factors": ["ap", "b", "ps"],
        "z_bounds_factors": ["ap_bnds", "b_bnds", "ps"],
    }
    terms = {
        name: {
            "id": name,
            "out_name": name,
            "data_type": "double",
            "long_name": f"Formula term {name}",
            "dimensions": ["alevel"] if name in {"a", "b", "a_bnds", "b_bnds"} else [],
        }
        for name in ("p0", "a", "b", "ps", "a_bnds", "b_bnds")
    }
    result = check_coordinate_catalog(
        nc,
        catalog(
            {"alevel": generic},
            model_levels={
                "standard_hybrid_sigma": level,
                "alternate_hybrid_sigma": alternate_level,
            },
            formula_terms=terms,
        ),
        severities=FAMILIES,
    )
    assert messages(result) == []
    assert "generic_level_name" not in lev.ncattrs()


@pytest.mark.parametrize("reverse_physical_profile", [False, True])
def test_generic_vertical_checks_formula_profile_at_one_horizontal_cell(
    nc, reverse_physical_profile
):
    nc.createDimension("lev", 3)
    nc.createDimension("lat", 2)
    nc.createDimension("lon", 2)
    nc.createDimension("bnds", 2)
    lev = nc.createVariable("lev", "f8", ("lev",))
    lev[:] = [1.0, 0.5, 0.0]
    lev.axis = "Z"
    lev.standard_name = "atmosphere_hybrid_sigma_pressure_coordinate"
    lev.units = "1"
    lev.positive = "down"
    lev.formula = "p = a + b*ps"
    lev.formula_terms = "a: a b: b ps: ps"
    a = nc.createVariable("a", "f8", ("lev",))
    a[:] = [0.0, 0.5, 1.0] if reverse_physical_profile else [1.0, 0.5, 0.0]
    nc.createVariable("b", "f8", ("lev",))[:] = 0.0
    nc.createVariable("ps", "f8", ("lat", "lon"))[:] = 100000.0

    for role, name, axis, units, data, bounds in (
        (
            "latitude",
            "lat",
            "Y",
            "degrees_north",
            [-45.0, 45.0],
            [[-90.0, 0.0], [0.0, 90.0]],
        ),
        (
            "longitude",
            "lon",
            "X",
            "degrees_east",
            [0.0, 180.0],
            [[-90.0, 90.0], [90.0, 270.0]],
        ),
    ):
        variable = nc.createVariable(name, "f8", (name,))
        variable[:] = data
        variable.axis = axis
        variable.standard_name = role
        variable.units = units
        variable.bounds = f"{name}_bnds"
        nc.createVariable(f"{name}_bnds", "f8", (name, "bnds"))[:] = bounds
    nc.createVariable("ta", "f4", ("lat", "lon", "lev"))

    horizontal = grid_catalog()
    generic = coordinate("alevel", "generic_vertical", "lev", axis="Z")
    level = {
        "id": "hybrid",
        "generic_level_name": "alevel",
        "out_name": "lev",
        "axis": "Z",
        "data_type": "double",
        "cf_standard_name": lev.standard_name,
        "units": "1",
        "positive": "down",
        "stored_direction": "decreasing",
        "formula": lev.formula,
        "z_factors": ["a", "b", "ps"],
        "bounds_required": False,
    }
    terms = {
        "a": {
            "id": "a",
            "out_name": "a",
            "data_type": "double",
            "dimensions": ["alevel"],
        },
        "b": {
            "id": "b",
            "out_name": "b",
            "data_type": "double",
            "dimensions": ["alevel"],
        },
        "ps": {
            "id": "ps",
            "out_name": "ps",
            "data_type": "double",
            "dimensions": ["longitude", "latitude"],
        },
    }
    cv = Catalog(
        project_id=horizontal.project_id,
        branded_variable_id=horizontal.branded_variable_id,
        branded_variable=horizontal.branded_variable,
        coordinate_ids=("alevel", "longitude", "latitude"),
        data_coordinates={**horizontal.data_coordinates, "alevel": generic},
        model_levels={"hybrid": level},
        formula_terms=terms,
        grid_variables=horizontal.grid_variables,
        grid_axes=horizontal.grid_axes,
    )

    result = check_coordinate_catalog(
        nc, cv, severities=FAMILIES, grid_topology="rectilinear"
    )
    direction = next(item for item in result if "COORD005" in item.name)
    if reverse_physical_profile:
        assert any(
            "Formula-derived physical profile" in message
            and "not strictly decreasing" in message
            for message in direction.msgs
        )
        result = check_coordinate_catalog(
            nc,
            cv,
            severities=FAMILIES,
            grid_topology="rectilinear",
            check_formula_derived_profile=False,
        )
        direction = next(item for item in result if "COORD005" in item.name)
        assert direction.value == (1, 1)
    else:
        assert direction.value == (1, 1)


def test_formula_profile_exception_is_contained(nc, monkeypatch):
    cv = _sigma_file_and_catalog(nc)

    def fail_profile(*args, **kwargs):
        raise RuntimeError("profile unavailable")

    monkeypatch.setattr(
        "checks.coordinate_checks.vertical.formula_vertical_profile",
        fail_profile,
    )

    result = check_coordinate_catalog(nc, cv, severities=FAMILIES)

    assert len(result) == len(FAMILIES)
    direction = next(item for item in result if "COORD005" in item.name)
    assert any(
        "RuntimeError: profile unavailable" in message for message in direction.msgs
    )
    assert next(item for item in result if "COORD012" in item.name).value == (1, 1)


def test_formula_term_long_name_uses_complete_descriptor(nc):
    nc.createDimension("lev", 2)
    lev = nc.createVariable("lev", "f8", ("lev",))
    lev[:] = [1.0, 0.5]
    lev.axis = "Z"
    lev.standard_name = "atmosphere_hybrid_sigma_pressure_coordinate"
    lev.units = "1"
    lev.positive = "down"
    lev.formula = "p = ap + b*ps"
    lev.formula_terms = "ap: ap b: b ps: ps"
    for name, dimensions in (("ap", ("lev",)), ("b", ("lev",)), ("ps", ())):
        variable = nc.createVariable(name, "f8", dimensions)
        if name in {"ap", "b"}:
            variable.long_name = f"vertical coordinate formula term: {name}(k)"
    nc.createVariable("ta", "f4", ("lev",))

    generic = coordinate("alevel", "generic_vertical", "lev", axis="Z")
    level = {
        "id": "alternate_hybrid_sigma",
        "generic_level_name": "alevel",
        "out_name": "lev",
        "axis": "Z",
        "data_type": "double",
        "cf_standard_name": lev.standard_name,
        "units": "1",
        "positive": "down",
        "stored_direction": "decreasing",
        "formula": lev.formula,
        # Resolved relationship records do not necessarily carry long_name.
        "z_factors": [{"id": name, "out_name": name} for name in ("ap", "b", "ps")],
        "bounds_required": False,
    }
    terms = {
        name: {
            "id": name,
            "out_name": name,
            "data_type": "double",
            "long_name": (
                f"vertical coordinate formula term: {name}"
                if name in {"ap", "b"}
                else ""
            ),
            "dimensions": ["alevel"] if name in {"ap", "b"} else [],
        }
        for name in ("ap", "b", "ps")
    }
    result = check_coordinate_catalog(
        nc,
        catalog(
            {"alevel": generic},
            model_levels={"alternate_hybrid_sigma": level},
            formula_terms=terms,
        ),
        severities=FAMILIES,
    )
    for name in ("ap", "b"):
        assert any(
            f"'{name}' long_name='vertical coordinate formula term: {name}(k)'; "
            f"the recommended value is 'vertical coordinate formula term: {name}'"
            in msg
            for msg in messages(result)
        )


def test_formula_factor_resolution_distinguishes_main_and_bounds_aliases():
    dimensions = [{"id": "alevel"}]
    terms = {
        "ap": {
            "id": "ap",
            "out_name": "ap",
            "long_name": "vertical coordinate formula term: ap",
            "dimensions": dimensions,
        },
        "ap_bnds": {
            "id": "ap_bnds",
            "out_name": "ap_bnds",
            "long_name": "vertical coordinate formula term: ap(k+1/2)",
            "dimensions": dimensions,
        },
    }
    # This mirrors the resolved ESGVoc relationship where both fields expose
    # the bounds reference. The field context determines the intended record.
    level = {
        "out_name": "lev",
        "formula": "p = ap",
        "z_factors": [{"id": "ap_bnds", "out_name": "ap_bnds"}],
        "z_bounds_factors": [{"id": "ap_bnds", "out_name": "ap_bnds"}],
    }
    resolved = {}

    assert expected_formula_terms(
        level,
        terms,
        generic_id="alevel",
        resolved=resolved,
    ) == {"ap": "ap"}
    assert resolved["ap"]["long_name"] == "vertical coordinate formula term: ap"
    assert expected_formula_terms(
        level,
        terms,
        generic_id="alevel",
        bounds=True,
    ) == {"ap": "ap_bnds"}


def test_generic_vertical_reports_formula_terms_from_selected_esgvoc_entry(nc):
    nc.createDimension("lev", 2)
    lev = nc.createVariable("lev", "f8", ("lev",))
    lev[:] = [1, 0]
    lev.axis = "Z"
    lev.standard_name = "model_level_number"
    lev.units = "1"
    lev.positive = "down"
    lev.formula = "z = lev"
    lev.formula_terms = "sigma: wrong"
    nc.createVariable("ta", "f4", ("lev",))
    generic = coordinate("alevel", "generic_vertical", "lev", axis="Z")
    level = {
        "id": "model_levels",
        "generic_level_name": "alevel",
        "out_name": "lev",
        "axis": "Z",
        "data_type": "double",
        "cf_standard_name": "model_level_number",
        "units": "1",
        "positive": "down",
        "stored_direction": "decreasing",
        "formula": "z = lev",
        "z_factors": [],
        "bounds_required": False,
    }
    result = check_coordinate_catalog(
        nc,
        catalog({"alevel": generic}, model_levels={"model_levels": level}),
        severities=FAMILIES,
    )
    assert any("formula_terms={'sigma': 'wrong'}" in msg for msg in messages(result))


def ambiguous_model_levels(generic_id="alevel", out_name="lev"):
    common = {
        "generic_level_name": generic_id,
        "out_name": out_name,
        "axis": "Z",
        "data_type": "double",
        "cf_standard_name": "atmosphere_hybrid_sigma_pressure_coordinate",
        "units": "1",
        "positive": "down",
        "bounds_required": False,
    }
    return {
        "standard_hybrid_sigma": {
            **common,
            "id": "standard_hybrid_sigma",
            "formula": "p = a*p0 + b*ps",
        },
        "alternate_hybrid_sigma": {
            **common,
            "id": "alternate_hybrid_sigma",
            "formula": "p = ap + b*ps",
        },
    }


def test_generic_vertical_missing_variable_names_esgvoc_out_name(nc):
    generic = coordinate("alevel", "generic_vertical", "model_lev", axis="Z")
    result = check_coordinate_catalog(
        nc,
        catalog(
            {"alevel": generic},
            model_levels=ambiguous_model_levels(out_name="model_lev"),
        ),
        severities=FAMILIES,
    )
    assert any(
        "Coordinate 'alevel' could not be verified. Expected is a generic "
        "vertical coordinate with out_name 'model_lev'. Variable 'model_lev' "
        "does not exist" in msg
        for msg in messages(result)
    )


def test_generic_vertical_requires_standard_name_for_model_selection(nc):
    nc.createDimension("lev", 2)
    nc.createVariable("lev", "f8", ("lev",))
    nc.createVariable("ta", "f4", ("lev",))
    generic = coordinate("alevel", "generic_vertical", "lev", axis="Z")
    result = check_coordinate_catalog(
        nc,
        catalog({"alevel": generic}, model_levels=ambiguous_model_levels()),
        severities=FAMILIES,
    )
    assert any(
        "has no standard_name, which is required to select" in msg
        for msg in messages(result)
    )


@pytest.mark.parametrize(
    ("formula", "expected"),
    [
        (None, "has no formula with which to select one"),
        ("p = wrong", "does not match any candidate formula"),
    ],
)
def test_generic_vertical_formula_explains_ambiguous_selection(nc, formula, expected):
    nc.createDimension("lev", 2)
    lev = nc.createVariable("lev", "f8", ("lev",))
    lev.standard_name = "atmosphere_hybrid_sigma_pressure_coordinate"
    if formula is not None:
        lev.formula = formula
    nc.createVariable("ta", "f4", ("lev",))
    generic = coordinate("alevel", "generic_vertical", "lev", axis="Z")
    result = check_coordinate_catalog(
        nc,
        catalog({"alevel": generic}, model_levels=ambiguous_model_levels()),
        severities=FAMILIES,
    )
    found = messages(result)
    assert any("Coordinate 'alevel' could not be verified" in msg for msg in found)
    assert any(expected in msg for msg in found)


@pytest.mark.parametrize("invalid", [-999.0, np.nan, np.inf])
def test_nonfinite_coordinates_fail_without_losing_bounds_alignment(nc, invalid):
    nc.createDimension("z", 3)
    nc.createDimension("bnds", 2)
    var = nc.createVariable("z", "f8", ("z",), fill_value=-999.0)
    var[:] = [1.0, invalid, 3.0]
    var.long_name = "Model coordinate"
    var.bounds = "z_bnds"
    nc.createVariable("z_bnds", "f8", ("z", "bnds"))[:] = [
        [0.5, 1.5],
        [1.5, 2.5],
        [2.5, 3.5],
    ]
    nc.createVariable("ta", "f4", ("z",))
    result = check_coordinate_catalog(
        nc, catalog({"z": coordinate("z", "standard_1d", "z")}), severities=FAMILIES
    )
    for code in ("COORD005", "COORD008"):
        finding = next(r for r in result if code in r.name)
        assert finding.msgs, code
        assert finding.weight == BaseCheck.HIGH


def test_missing_bounds_values_fail_explicitly(nc):
    nc.createDimension("z", 2)
    nc.createDimension("bnds", 2)
    var = nc.createVariable("z", "f8", ("z",))
    var[:] = [1.0, 2.0]
    var.long_name = "Model coordinate"
    var.bounds = "z_bnds"
    bounds = nc.createVariable("z_bnds", "f8", ("z", "bnds"))
    bounds[:] = np.ma.array(
        [[0.5, 1.5], [1.5, 2.5]], mask=[[False, True], [False, False]]
    )
    result = check_coordinate_catalog(
        nc, catalog({"z": coordinate("z", "standard_1d", "z")}), severities=FAMILIES
    )
    assert any(
        "'z_bnds' contains missing or non-finite values" in msg
        for msg in messages(result)
    )


@pytest.mark.parametrize("dimensions", [(), ("lat", "extra")])
def test_malformed_rectilinear_coordinate_returns_findings(nc, dimensions):
    for name in ("lat", "lon", "extra"):
        nc.createDimension(name, 2)
    for role, name, dims in [
        ("latitude", "lat", dimensions),
        ("longitude", "lon", ("lon",)),
    ]:
        var = nc.createVariable(name, "f8", dims)
        var.standard_name = role
        var[:] = 1.0
    result = check_coordinate_catalog(
        nc, grid_catalog(), severities=FAMILIES, grid_topology="rectilinear"
    )
    assert any("1-D coordinate variable" in msg for msg in messages(result))


@pytest.mark.parametrize("climatology", [False, True])
def test_scalar_time_does_not_crash_dependent_bounds_checks(nc, climatology):
    nc.createDimension("time", 1)
    nc.createDimension("bnds", 2)
    time = nc.createVariable("time", "f8")
    time.assignValue(0.5)
    time.axis = "T"
    time.standard_name = "time"
    time.units = "days since 2000-01-01"
    time.calendar = "standard"
    time.setncattr("climatology" if climatology else "bounds", "time_bnds")
    nc.createVariable("time_bnds", "f8", ("time", "bnds"))[:] = [[0, 1]]
    checker = Cmip7ProjectCheck()
    checker._load_split_config()
    checker._coordinate_catalog = catalog(
        {
            "time1": coordinate(
                "time1",
                "standard_1d",
                "time",
                axis="T",
                is_climatology=climatology,
                cf_standard_name="time",
                units="days since ?",
                bounds_required=True,
            )
        }
    )
    result = checker.check_Coordinate_Standard(nc)
    assert next(r for r in result if "COORD001" in r.name).msgs


def _projected_grid_file(nc, *, transpose=False, unrelated_axes=False):
    for name, length in (("x", 3), ("y", 2), ("unrelated", 4), ("vertices", 4)):
        nc.createDimension(name, length)
    for name, axis in (("x", "X"), ("y", "Y")):
        dimension = "unrelated" if unrelated_axes else name
        var = nc.createVariable(name, "f8", (dimension,))
        var.axis = axis
        var.standard_name = f"projection_{name}_coordinate"
        var.units = "m"
        var[:] = np.arange(len(nc.dimensions[dimension]))
    dimensions = ("x", "y") if transpose else ("y", "x")
    for role, units in (("latitude", "degrees_north"), ("longitude", "degrees_east")):
        var = nc.createVariable(role, "f8", dimensions)
        var.standard_name = role
        var.units = units
        var.bounds = f"vertices_{role}"
        var[:] = 0.0
        nc.createVariable(f"vertices_{role}", "f8", (*dimensions, "vertices"))[:] = 0.0
    nc.createVariable("ta", "f4", dimensions).coordinates = "latitude longitude"


def test_explicit_grid_axes_require_their_own_dimensions(nc):
    _projected_grid_file(nc, unrelated_axes=True)
    result = check_coordinate_catalog(
        nc, grid_catalog(), severities=FAMILIES, grid_topology="curvilinear"
    )
    found = messages(result)
    assert any("'x(x)'" in msg and "unrelated" in msg for msg in found)
    assert any("'y(y)'" in msg and "unrelated" in msg for msg in found)
    assert not any("required axis pair" in msg for msg in found)
    assert not any(
        "'x'" in msg and ("storage type" in msg or "units=" in msg)
        for msg in found
    )
    assert not any(
        "'y'" in msg and ("storage type" in msg or "units=" in msg)
        for msg in found
    )


def test_one_malformed_grid_axis_stops_checks_for_the_axis_pair(nc):
    for name, length in (
        ("x", 3),
        ("y", 2),
        ("unrelated", 2),
        ("vertices", 4),
    ):
        nc.createDimension(name, length)
    x = nc.createVariable("x", "f4", ("x",))
    x.axis = "wrong"
    x.standard_name = "wrong"
    x.units = "wrong_units"
    y = nc.createVariable("y", "f8", ("unrelated",))
    y.axis = "Y"
    y.standard_name = "projection_y_coordinate"
    y.units = "m"
    for role, units in (
        ("latitude", "degrees_north"),
        ("longitude", "degrees_east"),
    ):
        variable = nc.createVariable(role, "f8", ("y", "x"))
        variable.standard_name = role
        variable.units = units
        variable.bounds = f"vertices_{role}"
        nc.createVariable(
            f"vertices_{role}", "f8", ("y", "x", "vertices")
        )
    data = nc.createVariable("ta", "f4", ("y", "x"))
    data.coordinates = "latitude longitude"

    results = check_coordinate_catalog(
        nc, grid_catalog(), severities=FAMILIES, grid_topology="curvilinear"
    )

    grid = next(result for result in results if result.name.endswith("coordinates"))
    assert len(grid.msgs) == 1
    assert "grid axis 'y'" in grid.msgs[0]
    assert not any("required axis pair" in msg for msg in messages(results))
    assert not any(
        "'x'" in msg
        and (
            "storage type" in msg
            or "standard_name=" in msg
            or "units=" in msg
            or "not strictly monotonic" in msg
        )
        for msg in messages(results)
    )


def test_transposed_curvilinear_grid_is_checked_against_cv_dimensions(nc):
    _projected_grid_file(nc, transpose=True)
    result = check_coordinate_catalog(
        nc, grid_catalog(), severities=FAMILIES, grid_topology="curvilinear"
    )
    for name in ("latitude", "longitude", "vertices_latitude", "vertices_longitude"):
        assert any(
            f"'{name}'" in msg and "dimension order" in msg for msg in messages(result)
        )
    assert next(r for r in result if "COORD002" in r.name).msgs


def test_vertex_dimensions_use_their_own_cv_record(nc):
    _projected_grid_file(nc)
    cv = grid_catalog()
    cv.grid_variables["vertices_latitude"]["dimensions"] = [
        "longitude",
        "latitude",
        "vertices",
    ]
    result = check_coordinate_catalog(
        nc, cv, severities=FAMILIES, grid_topology="curvilinear"
    )
    assert any(
        "'vertices_latitude'" in msg and "dimension order" in msg
        for msg in messages(result)
    )


def _sigma_file_and_catalog(nc, *, bounds_name="lev_bnds", ptop_dimensions=()):
    nc.createDimension("lev", 2)
    nc.createDimension("bnds", 2)
    lev = nc.createVariable("lev", "f8", ("lev",))
    lev[:] = [0.75, 0.25]
    lev.axis = "Z"
    lev.standard_name = "atmosphere_sigma_coordinate"
    lev.positive = "down"
    lev.formula = "p = ptop + sigma*(ps - ptop)"
    lev.formula_terms = "ptop: ptop ps: ps sigma: lev"
    lev.bounds = bounds_name
    bounds = nc.createVariable(bounds_name, "f8", ("lev", "bnds"))
    bounds[:] = [[1.0, 0.5], [0.5, 0.0]]
    bounds.formula_terms = f"ptop: ptop ps: ps sigma: {bounds_name}"
    nc.createVariable("ptop", "f8", ptop_dimensions)[:] = 100.0
    nc.createVariable("ps", "f8")[:] = 100000.0
    nc.createVariable("ta", "f4", ("lev",))
    level = {
        "id": "sigma",
        "generic_level_name": "alevel",
        "out_name": "lev",
        "axis": "Z",
        "data_type": "double",
        "cf_standard_name": lev.standard_name,
        "positive": "down",
        "stored_direction": "decreasing",
        "formula": lev.formula,
        "z_factors": ["ptop", "ps"],
        "z_bounds_factors": ["ptop", "ps"],
        "bounds_required": True,
    }
    return catalog(
        {"alevel": coordinate("alevel", "generic_vertical", "lev", axis="Z")},
        model_levels={"sigma": level},
        formula_terms={
            name: {"id": name, "out_name": name, "data_type": "double"}
            for name in ("ptop", "ps")
        },
    )


def test_generic_vertical_computed_standard_name_is_required_only_when_defined(nc):
    cv = _sigma_file_and_catalog(nc)
    lev = nc.variables["lev"]
    lev.computed_standard_name = "model_specific_height"

    result = check_coordinate_catalog(nc, cv, severities=FAMILIES)
    assert any(
        "defines computed_standard_name='model_specific_height'" in msg
        and "attribute to be absent" in msg
        for msg in messages(result)
    )

    result = check_coordinate_catalog(
        nc,
        cv,
        severities=FAMILIES_WITH_INFORMATION,
        attributes_allowed_when_unset=("computed_standard_name",),
    )
    metadata = next(item for item in result if "COORD003" in item.name)
    assert metadata.value == (1, 1)
    information = next(item for item in result if "COORD004a" in item.name)
    assert information.weight == BaseCheck.LOW
    assert any(
        "optional attribute computed_standard_name='model_specific_height'" in msg
        and "this value cannot be verified" in msg
        for msg in information.msgs
    )

    cv.model_levels["sigma"]["computed_standard_name"] = "air_pressure"
    result = check_coordinate_catalog(
        nc,
        cv,
        severities=FAMILIES_WITH_INFORMATION,
        attributes_allowed_when_unset=("computed_standard_name",),
    )
    metadata = next(item for item in result if "COORD003" in item.name)
    assert metadata.weight == BaseCheck.HIGH
    assert any(
        "'lev' computed_standard_name='model_specific_height'; the required value "
        "is 'air_pressure'" in msg
        for msg in metadata.msgs
    )

    lev.computed_standard_name = "air_pressure"
    result = check_coordinate_catalog(
        nc,
        cv,
        severities=FAMILIES_WITH_INFORMATION,
        attributes_allowed_when_unset=("computed_standard_name",),
    )
    assert not any("computed_standard_name" in msg for msg in messages(result))


def test_cmip7_reports_allowed_computed_standard_name_at_low_severity(nc):
    cv = _sigma_file_and_catalog(nc)
    nc.variables["lev"].computed_standard_name = "model_specific_height"
    checker = Cmip7ProjectCheck()
    checker._load_split_config()
    checker._coordinate_catalog = cv

    result = checker.check_Coordinate_Standard(nc)

    information = next(item for item in result if "COORD004a" in item.name)
    assert information.weight == BaseCheck.LOW
    assert any(
        "computed_standard_name='model_specific_height'" in message
        for message in information.msgs
    )


def test_generic_vertical_empty_cv_attribute_requires_file_attribute_absence(nc):
    cv = _sigma_file_and_catalog(nc)
    cv.model_levels["sigma"]["positive"] = ""

    result = check_coordinate_catalog(nc, cv, severities=FAMILIES)

    metadata = next(item for item in result if "COORD003" in item.name)
    assert metadata.weight == BaseCheck.HIGH
    assert any(
        "defines positive='down'" in message and "attribute to be absent" in message
        for message in metadata.msgs
    )


@pytest.mark.parametrize("file_value", ["z = unexpected", ""])
def test_generic_vertical_empty_cv_formula_requires_attribute_absence(nc, file_value):
    cv = _sigma_file_and_catalog(nc)
    cv.model_levels["sigma"]["formula"] = ""
    nc.variables["lev"].formula = file_value

    result = check_coordinate_catalog(nc, cv, severities=FAMILIES)

    formula = next(item for item in result if "COORD012" in item.name)
    assert formula.weight == BaseCheck.HIGH
    assert any(
        "formula" in message and "attribute to be absent" in message
        for message in formula.msgs
    )

    result = check_coordinate_catalog(
        nc,
        cv,
        severities=FAMILIES_WITH_INFORMATION,
        attributes_allowed_when_unset=("formula",),
    )
    assert not any("attribute to be absent" in message for message in messages(result))
    information = next(item for item in result if "COORD004a" in item.name)
    assert information.weight == BaseCheck.LOW
    assert any(
        "defines optional attribute formula=" in message
        and "cannot be verified" in message
        for message in information.msgs
    )


@pytest.mark.parametrize("file_value", ["sigma: lev", ""])
def test_generic_vertical_without_formula_terms_requires_attribute_absence(
    nc, file_value
):
    cv = _sigma_file_and_catalog(nc)
    cv.model_levels["sigma"]["formula"] = ""
    cv.model_levels["sigma"]["z_factors"] = []
    nc.variables["lev"].delncattr("formula")
    nc.variables["lev"].formula_terms = file_value

    result = check_coordinate_catalog(nc, cv, severities=FAMILIES)

    formula = next(item for item in result if "COORD012" in item.name)
    assert formula.weight == BaseCheck.HIGH
    assert any(
        "defines formula_terms=" in message and "attribute to be absent" in message
        for message in formula.msgs
    )

    result = check_coordinate_catalog(
        nc,
        cv,
        severities=FAMILIES_WITH_INFORMATION,
        attributes_allowed_when_unset=("formula_terms",),
    )
    assert not any("attribute to be absent" in message for message in messages(result))
    information = next(item for item in result if "COORD004a" in item.name)
    assert information.weight == BaseCheck.LOW
    assert any(
        "defines optional attribute formula_terms=" in message
        and "cannot be verified" in message
        for message in information.msgs
    )


@pytest.mark.parametrize("dimensions", [(), ("lev",)])
def test_scalar_formula_terms_are_dimensionless(nc, dimensions):
    cv = _sigma_file_and_catalog(nc, ptop_dimensions=dimensions)
    result = check_coordinate_catalog(nc, cv, severities=FAMILIES)
    if dimensions:
        assert any(
            "Formula term 'ptop' has dimensions ['lev']" in msg
            for msg in messages(result)
        )
    else:
        assert messages(result) == []


@pytest.mark.parametrize("alternate_first", [False, True])
def test_formula_factor_descriptor_selection_is_independent_of_collection_order(
    nc, alternate_first
):
    cv = _sigma_file_and_catalog(nc)
    # The same file name can refer to a descriptor with a different type/dimensions.
    alternate = {
        "ps1": {
            "id": "ps1",
            "out_name": "ps",
            "data_type": "real",
            "dimensions": ["alevel"],
        }
    }
    records = (
        {**alternate, **cv.formula_terms}
        if alternate_first
        else {**cv.formula_terms, **alternate}
    )
    cv.formula_terms.clear()
    cv.formula_terms.update(records)
    assert messages(check_coordinate_catalog(nc, cv, severities=FAMILIES)) == []


@pytest.mark.parametrize("embedded_reference", [False, True])
def test_formula_factor_uses_referenced_id_with_distinct_out_name(
    nc, embedded_reference
):
    cv = _sigma_file_and_catalog(nc)
    cv.formula_terms["ps1"] = {
        "id": "ps1",
        "out_name": "ps",
        "data_type": "double",
    }
    reference = {"id": "ps1"} if embedded_reference else "ps1"
    cv.model_levels["sigma"]["z_factors"] = ["ptop", reference]
    cv.model_levels["sigma"]["z_bounds_factors"] = ["ptop", reference]
    # Only the referenced descriptor is authoritative, even with the same out_name.
    cv.formula_terms["ps"]["data_type"] = "integer"
    assert messages(check_coordinate_catalog(nc, cv, severities=FAMILIES)) == []


def test_missing_formula_descriptor_is_reported(nc):
    cv = _sigma_file_and_catalog(nc)
    del cv.formula_terms["ptop"]
    assert any(
        "'ptop' has no usable coordinate-catalogue descriptor" in msg
        for msg in messages(check_coordinate_catalog(nc, cv, severities=FAMILIES))
    )


def test_renamed_vertical_bounds_do_not_rewrite_cv_formula_terms(nc):
    cv = _sigma_file_and_catalog(nc, bounds_name="custom_bounds")
    result = check_coordinate_catalog(nc, cv, severities=FAMILIES)
    formula = next(r for r in result if "COORD012" in r.name)
    assert formula.weight == BaseCheck.HIGH
    assert any("'sigma': 'lev_bnds'" in msg for msg in formula.msgs)
    assert any("'lev_bnds'" in msg and "absent" in msg for msg in formula.msgs)
    assert next(r for r in result if "COORD009" in r.name).weight == BaseCheck.MEDIUM


@pytest.mark.parametrize("formula", [None, "p = ptop + sigma*(ps - ptop)", "p = wrong"])
def test_model_bounds_formula_is_optional_but_must_match_parent(nc, formula):
    cv = _sigma_file_and_catalog(nc)
    if formula is not None:
        nc.variables["lev_bnds"].formula = formula
    result = check_coordinate_catalog(nc, cv, severities=FAMILIES)
    if formula == "p = wrong":
        assert any(
            "same formula as its parent 'lev'" in msg for msg in messages(result)
        )
    else:
        assert messages(result) == []


@pytest.mark.parametrize("kind", ["ordinary", "time", "model"])
def test_bounds_attributes_are_delegated_to_cf_checker(nc, kind):
    if kind == "model":
        cv = _sigma_file_and_catalog(nc)
        bounds = nc.variables["lev_bnds"]
    else:
        name = "time" if kind == "time" else "z"
        nc.createDimension(name, 2)
        nc.createDimension("bnds", 2)
        var = nc.createVariable(name, "f8", (name,))
        var[:] = [0.5, 1.5]
        var.long_name = name
        var.bounds = f"{name}_bnds"
        entry = coordinate(name, "standard_1d", name)
        if kind == "time":
            var.axis = entry["axis"] = "T"
            var.calendar = "standard"
        bounds = nc.createVariable(var.bounds, "f8", (name, "bnds"))
        bounds[:] = [[0, 1], [1, 2]]
        cv = catalog({name: entry})
    bounds.units = "nonsense"
    result = check_coordinate_catalog(nc, cv, severities=FAMILIES)
    bounds_result = next(r for r in result if "COORD008" in r.name)
    assert not any("unexpected attributes" in msg for msg in bounds_result.msgs)
    assert bounds_result.weight == BaseCheck.HIGH


def _time_entry():
    return coordinate(
        "time",
        "standard_1d",
        "time",
        axis="T",
        cf_standard_name="time",
        units="days since ?",
    )


def _time_coordinate(nc):
    nc.createDimension("time", 2)
    time = nc.createVariable("time", "f8", ("time",))
    time[:] = [0.0, 1.0]
    time.axis = "T"
    time.standard_name = "time"
    time.units = "days since 1850-01-01"
    time.calendar = "proleptic_gregorian"


def _hybrid_site_file_and_catalog(
    nc, ps_dimensions, generic_id="alevel", site_name="site"
):
    """Hybrid sigma-pressure station data like cl_tpt-al-hs-u:
    ta(time, site, lev) with ps(time, site) and lat/lon as auxiliaries."""
    _time_coordinate(nc)
    nc.createDimension(site_name, 3)
    nc.createDimension("lev", 2)
    nc.createDimension("bnds", 2)
    lev = nc.createVariable("lev", "f8", ("lev",))
    lev[:] = [1.0, 0.5]
    lev.axis = "Z"
    lev.standard_name = "atmosphere_hybrid_sigma_pressure_coordinate"
    lev.units = "1"
    lev.positive = "down"
    lev.formula = "p = ap + b*ps"
    lev.formula_terms = "ap: ap b: b ps: ps"
    lev.bounds = "lev_bnds"
    nc.createVariable("lev_bnds", "f8", ("lev", "bnds"))[:] = [[1.2, 0.8], [0.8, 0.2]]
    nc.variables["lev_bnds"].formula_terms = "ap: ap_bnds b: b_bnds ps: ps"
    for name, values in (("ap", [100.0, 50.0]), ("b", [0.9, 0.45])):
        nc.createVariable(name, "f8", ("lev",))[:] = values
        nc.createVariable(f"{name}_bnds", "f8", ("lev", "bnds"))
    ps = nc.createVariable("ps", "f8", ps_dimensions)
    ps[:] = np.full([nc.dimensions[d].size for d in ps_dimensions], 100000.0)
    for name in ("ap", "b", "ps", "ap_bnds", "b_bnds"):
        nc.variables[name].long_name = f"Formula term {name}"
    data = nc.createVariable("ta", "f4", ("time", site_name, "lev"))
    for role, units in (
        ("latitude", "degrees_north"),
        ("longitude", "degrees_east"),
    ):
        auxiliary = nc.createVariable(role, "f8", (site_name,))
        auxiliary[:] = [0.0, 1.0, 2.0]
        auxiliary.standard_name = role
        auxiliary.units = units
    data.coordinates = "latitude longitude"

    level = {
        "id": "alternate_hybrid_sigma",
        "generic_level_name": generic_id,
        "out_name": "lev",
        "axis": "Z",
        "data_type": "double",
        "cf_standard_name": "atmosphere_hybrid_sigma_pressure_coordinate",
        "units": "1",
        "positive": "down",
        "stored_direction": "decreasing",
        "bounds_required": True,
        "formula": "p = ap + b*ps",
        "z_factors": ["ap", "b", "ps"],
        "z_bounds_factors": ["ap_bnds", "b_bnds", "ps"],
    }
    level_terms = ("ap", "b", "ap_bnds", "b_bnds")
    terms = {
        name: {
            "id": name,
            "out_name": name,
            "data_type": "double",
            "long_name": f"Formula term {name}",
            # ps is described on the generic horizontal grid, as registered.
            "dimensions": (
                [generic_id] if name in level_terms else ["longitude", "latitude", "time"]
            ),
        }
        for name in ("ap", "b", "ps", "ap_bnds", "b_bnds")
    }
    return catalog(
        {
            generic_id: coordinate(generic_id, "generic_vertical", "lev", axis="Z"),
            "site": coordinate("site", "site", site_name, data_type="integer"),
            "time": _time_entry(),
            "longitude": coordinate("longitude", "generic_horizontal", "lon"),
            "latitude": coordinate("latitude", "generic_horizontal", "lat"),
        },
        dimensions=[generic_id, "site", "time"],
        model_levels={"alternate_hybrid_sigma": level},
        formula_terms=terms,
    )


@pytest.mark.parametrize("site_name", ["site", "station"])
@pytest.mark.parametrize("generic_id", ["alevel", "alevhalf"])
@pytest.mark.parametrize(
    ("ps_dimensions", "expected"),
    [
        (("time", "site"), None),
        (("time",), ["time", "site"]),
        (("site", "time"), ["time", "site"]),
    ],
    ids=["ps_time_site", "ps_without_site", "ps_reversed_dimensions"],
)
def test_formula_term_on_generic_horizontal_grid_uses_site_dimension(
    nc, ps_dimensions, expected, generic_id, site_name
):
    """For station data, the site dimension replaces the generic horizontal
    coordinates in formula-term definitions (ps(time, site)), on full and
    half model levels (e.g. cl_tpt-al-hs-u, rlu_tpt-alh-hs-u)."""
    ps_dimensions = tuple(site_name if d == "site" else d for d in ps_dimensions)
    if expected is not None:
        expected = [site_name if d == "site" else d for d in expected]
    cv = _hybrid_site_file_and_catalog(nc, ps_dimensions, generic_id, site_name)

    result = check_coordinate_catalog(
        nc,
        cv,
        severities=FAMILIES,
        unstructured_latitude_longitude_for=("site",),
    )

    ps_messages = [msg for msg in messages(result) if "Formula term 'ps'" in msg]
    if expected is None:
        assert messages(result) == []
    else:
        assert messages(result) == ps_messages
        assert len(ps_messages) == 1
        assert f"netCDF/C dimensions are {expected}" in ps_messages[0]


def _unstructured_grid(nc):
    """latitude/longitude on a shared cell dimension with vertices."""
    nc.createDimension("cell", 3)
    nc.createDimension("vertices", 4)
    for role, units in (
        ("latitude", "degrees_north"),
        ("longitude", "degrees_east"),
    ):
        variable = nc.createVariable(role, "f8", ("cell",))
        variable[:] = [0.0, 1.0, 2.0]
        variable.standard_name = role
        variable.units = units
        variable.bounds = f"vertices_{role}"
        nc.createVariable(f"vertices_{role}", "f8", ("cell", "vertices"))[:] = (
            np.zeros((3, 4))
        )


def _unstructured_model_level_catalog(generic_id, level, terms):
    horizontal = grid_catalog()
    return Catalog(
        project_id=horizontal.project_id,
        branded_variable_id=horizontal.branded_variable_id,
        branded_variable=horizontal.branded_variable,
        coordinate_ids=("longitude", "latitude", generic_id, "time"),
        data_coordinates={
            **horizontal.data_coordinates,
            generic_id: coordinate(generic_id, "generic_vertical", "lev", axis="Z"),
            "time": _time_entry(),
        },
        model_levels={level["id"]: level},
        formula_terms=terms,
        grid_variables=horizontal.grid_variables,
        grid_axes=horizontal.grid_axes,
    )


def _formula_term_messages(result, name):
    return [msg for msg in messages(result) if f"Formula term '{name}'" in msg]


@pytest.mark.parametrize("generic_id", ["alevel", "alevhalf"])
@pytest.mark.parametrize(
    ("ps_dimensions", "expected"),
    [
        (("time", "cell"), None),
        (("time",), ["time", "cell"]),
        (("cell", "time"), ["time", "cell"]),
    ],
    ids=["ps_time_cell", "ps_without_cell", "ps_reversed_dimensions"],
)
def test_formula_term_on_unstructured_grid_uses_cell_dimension(
    nc, ps_dimensions, expected, generic_id
):
    """Model-level output on unstructured grids (e.g. ICON, AWI):
    ps(time, cell) for ta(time, lev, cell)."""
    _unstructured_grid(nc)
    _time_coordinate(nc)
    nc.createDimension("lev", 2)
    lev = nc.createVariable("lev", "f8", ("lev",))
    lev[:] = [1.0, 0.5]
    lev.axis = "Z"
    lev.standard_name = "atmosphere_hybrid_sigma_pressure_coordinate"
    lev.units = "1"
    lev.positive = "down"
    lev.formula = "p = ap + b*ps"
    lev.formula_terms = "ap: ap b: b ps: ps"
    for name, values in (("ap", [100.0, 50.0]), ("b", [0.9, 0.45])):
        nc.createVariable(name, "f8", ("lev",))[:] = values
    ps = nc.createVariable("ps", "f8", ps_dimensions)
    ps[:] = np.full([nc.dimensions[d].size for d in ps_dimensions], 100000.0)
    for name in ("ap", "b", "ps"):
        nc.variables[name].long_name = f"Formula term {name}"
    ta = nc.createVariable("ta", "f4", ("time", "lev", "cell"))
    ta.coordinates = "latitude longitude"

    level = {
        "id": "alternate_hybrid_sigma",
        "generic_level_name": generic_id,
        "out_name": "lev",
        "axis": "Z",
        "data_type": "double",
        "cf_standard_name": lev.standard_name,
        "units": "1",
        "positive": "down",
        "stored_direction": "decreasing",
        "bounds_required": False,
        "formula": lev.formula,
        "z_factors": ["ap", "b", "ps"],
    }
    terms = {
        name: {
            "id": name,
            "out_name": name,
            "data_type": "double",
            "long_name": f"Formula term {name}",
            "dimensions": (
                [generic_id] if name in {"ap", "b"} else ["longitude", "latitude", "time"]
            ),
        }
        for name in ("ap", "b", "ps")
    }
    cv = _unstructured_model_level_catalog(generic_id, level, terms)

    result = check_coordinate_catalog(
        nc, cv, severities=FAMILIES, grid_topology="unstructured"
    )

    ps_messages = _formula_term_messages(result, "ps")
    if expected is None:
        assert messages(result) == []
    else:
        assert messages(result) == ps_messages
        assert len(ps_messages) == 1
        assert f"netCDF/C dimensions are {expected}" in ps_messages[0]


@pytest.mark.parametrize(
    ("eta_dimensions", "depth_dimensions", "expected"),
    [
        (("time", "cell"), ("cell",), {}),
        (("time",), ("cell",), {"eta": ["time", "cell"]}),
        (("time", "cell"), (), {"depth": ["cell"]}),
    ],
    ids=["eta_time_cell_depth_cell", "eta_without_cell", "depth_without_cell"],
)
def test_ocean_formula_terms_on_unstructured_grid_use_cell_dimension(
    nc, eta_dimensions, depth_dimensions, expected
):
    """Parametric ocean levels (olevel) on an unstructured grid:
    eta(time, cell) and depth(cell) for thetao(time, lev, cell)."""
    _unstructured_grid(nc)
    _time_coordinate(nc)
    nc.createDimension("lev", 2)
    lev = nc.createVariable("lev", "f8", ("lev",))
    lev[:] = [-0.25, -0.75]
    lev.axis = "Z"
    lev.standard_name = "ocean_sigma_coordinate"
    lev.units = "1"
    lev.positive = "up"
    lev.formula = "z(n,k,j,i) = eta(n,j,i) + sigma(k)*(depth(j,i)+eta(n,j,i))"
    lev.formula_terms = "sigma: lev eta: eta depth: depth"
    for name, dimensions, value in (
        ("eta", eta_dimensions, 0.0),
        ("depth", depth_dimensions, 100.0),
    ):
        variable = nc.createVariable(name, "f8", dimensions)
        variable[:] = np.full([nc.dimensions[d].size for d in dimensions], value)
        variable.long_name = f"Formula term {name}"
    thetao = nc.createVariable("ta", "f4", ("time", "lev", "cell"))
    thetao.coordinates = "latitude longitude"

    level = {
        "id": "ocean_sigma",
        "generic_level_name": "olevel",
        "out_name": "lev",
        "axis": "Z",
        "data_type": "double",
        "cf_standard_name": lev.standard_name,
        "units": "1",
        "positive": "up",
        "stored_direction": "decreasing",
        "bounds_required": False,
        "formula": lev.formula,
        "z_factors": ["eta", "depth"],
    }
    terms = {
        "eta": {
            "id": "eta",
            "out_name": "eta",
            "data_type": "double",
            "long_name": "Formula term eta",
            "dimensions": ["longitude", "latitude", "time"],
        },
        "depth": {
            "id": "depth",
            "out_name": "depth",
            "data_type": "double",
            "long_name": "Formula term depth",
            "dimensions": ["longitude", "latitude"],
        },
    }
    cv = _unstructured_model_level_catalog("olevel", level, terms)

    result = check_coordinate_catalog(
        nc, cv, severities=FAMILIES, grid_topology="unstructured"
    )

    if not expected:
        assert messages(result) == []
    for name in ("eta", "depth"):
        term_messages = _formula_term_messages(result, name)
        if name in expected:
            assert len(term_messages) == 1, term_messages
            assert f"netCDF/C dimensions are {expected[name]}" in term_messages[0]
        else:
            assert term_messages == [], term_messages
    assert not [m for m in messages(result) if "physical vertical profile" in m]
