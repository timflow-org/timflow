from pathlib import Path

import numpy as np
import pytest

import timflow.steady as tfs

# ── Shared component definitions ──────────────────────────────────────────────

XY_POLYGON: list[list[int]] = [[-10, -10], [10, -10], [10, 10], [-10, 10]]

INHOM_COMPONENTS_MAQ: list[tuple[str, dict]] = [
    ("PolygonInhomMaq", {}),
    ("BuildingPitMaq", {}),
    ("LeakyBuildingPitMaq", {}),
]

INHOM_COMPONENTS_3D: list[tuple[str, dict]] = [
    ("PolygonInhom3D", {}),
    ("BuildingPit3D", {}),
    ("LeakyBuildingPit3D", {}),
]

WELL_COMPONENTS: list[tuple[str, dict]] = [
    ("Well", {}),
    ("HeadWell", {"res": 1}),
    ("TargetHeadWell", {}),
    ("WellString", {"xy": [[-1, 0], [0, 0], [1, 0]]}),
    ("HeadWellString", {"xy": [[-1, 0], [0, 0], [1, 0]]}),
    (
        "TargetHeadWellString",
        {"xy": [[-1, 0], [0, 0], [1, 0]], "res": 2.0, "hcp": 1.0, "xcp": 0, "ycp": 0},
    ),
]

LINESINK_COMPONENTS: list[tuple[str, dict]] = [
    ("River", {}),
    ("Ditch", {}),
    ("RiverString", {}),  # defaults
    (
        "RiverString",  # all strings in layer 1
        {
            "xy": [[-10, -10], [10, -10], [10, 10], [-10, 10]],
            "layers": 1,
        },
    ),
    (
        "RiverString",  # all strings in layers 0, 1, 2 as list
        {"xy": [[-10, -10], [10, -10], [10, 10], [-10, 10]], "layers": [0, 1, 2]},
    ),
    (
        "RiverString",  # all strings in layer 0, 1, and 2 as 1d-array
        {
            "xy": [[-10, -10], [10, -10], [10, 10], [-10, 10]],
            "layers": np.array([0, 1, 2]),
        },
    ),
    (
        "RiverString",  # layers specified per string
        {
            "xy": [[-10, -10], [10, -10], [10, 10], [-10, 10]],
            "layers": [[0], [1], [0, 1]],
        },
    ),
    (
        "RiverString",  # layers specified per string 2d-array
        {
            "xy": [[-10, -10], [10, -10], [10, 10], [-10, 10]],
            "layers": np.array([[0, 1], [0, 1], [0, 1]]),
        },
    ),
    ("DitchString", {}),
    ("CollectorWell", {"xy": [[1, 0, 10, 0], [0, 1, 0, 10]]}),
    ("RadialCollectorWell", {}),
]

# Flattened (model, model_kwargs, component, kwargs) cases for test_linesink.
LINESINK_TEST_CASES: list[tuple[str, dict, str, dict]] = [
    *(
        ("ModelMaq", {"z": [0, -9, -10, -19, -20, -30], "c": [10, 20]}, component, kwargs)
        for component, kwargs in LINESINK_COMPONENTS
    ),
    *(
        ("Model3D", {"z": [0, -10, -20, -30]}, component, kwargs)
        for component, kwargs in LINESINK_COMPONENTS
    ),
]

LINEDOUBLET_COMPONENTS: list[tuple[str, dict]] = [
    ("ImpermeableWall", {}),
    ("ImpermeableWallString", {}),
    ("LeakyWall", {"res": 1}),
    ("LeakyWallString", {}),
]

OTHER_COMPONENTS: list[tuple[str, dict]] = [
    ("CircAreaSink", {}),
    ("Constant", {}),
    ("Uflow", {"slope": 1e-4, "angle": 0.0}),
]


# ── Helper ────────────────────────────────────────────────────────────────────


def _assert_json_roundtrip(model_in: tfs.Model, file_path: Path) -> None:
    """Write *model_in* to JSON, reload it, and assert the roundtrip is lossless."""
    model_in.to_json(file_path)
    model_out = type(model_in).from_json(file_path)
    # Assert that model_out is not a reference to model_in
    assert model_out is not model_in
    # Assert all kwargs are the same
    assert model_out.to_dict() == model_in.to_dict()


# ── ModelMaq / Model3D tests (shared components, parametrized over model type) ─


@pytest.mark.parametrize("model_name", ["ModelMaq", "Model3D"])
@pytest.mark.parametrize(("component", "kwargs"), WELL_COMPONENTS)
def test_wells(model_name: str, component: str, kwargs: dict, tmp_path) -> None:
    model_in = getattr(tfs, model_name)()
    getattr(tfs, component)(model_in, **kwargs)
    model_in.solve()
    _assert_json_roundtrip(model_in, tmp_path / "well.json")


@pytest.mark.parametrize(
    ("model_name", "model_kwargs", "component", "kwargs"),
    LINESINK_TEST_CASES,
)
def test_linesink(
    model_name: str,
    model_kwargs: dict,
    component: str,
    kwargs: dict,
    tmp_path,
) -> None:
    model_in = getattr(tfs, model_name)(**model_kwargs)
    getattr(tfs, component)(model_in, **kwargs)
    model_in.solve()
    _assert_json_roundtrip(model_in, tmp_path / "linesink.json")


@pytest.mark.parametrize("model_name", ["ModelMaq", "Model3D"])
@pytest.mark.parametrize(("component", "kwargs"), LINEDOUBLET_COMPONENTS)
def test_linedoublet(model_name: str, component: str, kwargs: dict, tmp_path) -> None:
    model_in = getattr(tfs, model_name)()
    getattr(tfs, component)(model_in, **kwargs)
    model_in.solve()
    _assert_json_roundtrip(model_in, tmp_path / "linedoublet.json")


@pytest.mark.parametrize("model_name", ["ModelMaq", "Model3D"])
@pytest.mark.parametrize(("component", "kwargs"), OTHER_COMPONENTS)
def test_other(model_name: str, component: str, kwargs: dict, tmp_path) -> None:
    model_in = getattr(tfs, model_name)()
    getattr(tfs, component)(model_in, **kwargs)
    model_in.solve()
    _assert_json_roundtrip(model_in, tmp_path / "other.json")


# ── Inhom tests (kept separate: Maq and 3D use different component names and
#    deliberately different solve ordering) ────────────────────────────────────


@pytest.mark.parametrize(("component", "kwargs"), INHOM_COMPONENTS_MAQ)
def test_model_maq_inhoms(component: str, kwargs: dict, tmp_path) -> None:
    model_in = tfs.ModelMaq()
    tfs.Constant(model_in, xr=0, yr=0, hr=0)
    getattr(tfs, component)(model_in, XY_POLYGON, **kwargs)
    model_in.solve()
    _assert_json_roundtrip(model_in, tmp_path / "inhom.json")


@pytest.mark.parametrize(("component", "kwargs"), INHOM_COMPONENTS_3D)
def test_model_3D_inhoms(component: str, kwargs: dict, tmp_path) -> None:
    model_in = tfs.Model3D()
    tfs.Constant(model_in, xr=0, yr=0, hr=0)
    model_in.solve()
    getattr(tfs, component)(model_in, XY_POLYGON, **kwargs)
    _assert_json_roundtrip(model_in, tmp_path / "inhom.json")


# ── ModelXsection tests ───────────────────────────────────────────────────────


@pytest.mark.parametrize(
    ("component", "kwargs"),
    [
        ("XsectionMaq", {"x1": -np.inf, "x2": np.inf}),
        ("Xsection3D", {"x1": -np.inf, "x2": np.inf, "kaq": 1}),
    ],
)
def test_model_xsection(component: str, kwargs: dict, tmp_path) -> None:
    model_in = tfs.ModelXsection()
    getattr(tfs, component)(model_in, **kwargs)
    model_in.solve()
    _assert_json_roundtrip(model_in, tmp_path / "xsection.json")


@pytest.mark.parametrize(
    ("component", "kwargs"),
    [
        ("LeakyWall1D", {"res": 0.5}),
        ("LineSink1D", {}),
        ("River1D", {}),
    ],
)
def test_model_xsection_1D(component: str, kwargs: dict, tmp_path) -> None:
    model_in = tfs.ModelXsection()
    tfs.XsectionMaq(model_in, x1=-np.inf, x2=np.inf)
    getattr(tfs, component)(model_in, **kwargs)
    model_in.solve()
    _assert_json_roundtrip(model_in, tmp_path / "xsection_1d.json")


def test_model_xsection_wall(tmp_path) -> None:
    model_in = tfs.ModelXsection()
    tfs.XsectionMaq(model_in, x1=-np.inf, x2=np.inf)
    tfs.River1D(model_in, xls=1)
    tfs.ImpermeableWall1D(model_in)
    model_in.solve()
    _assert_json_roundtrip(model_in, tmp_path / "xsection_wall.json")
