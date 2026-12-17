import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402
from matplotlib.colors import to_rgba  # noqa: E402

import timflow as tf  # noqa: E402
import timflow.xsection as tfx  # noqa: E402


@pytest.fixture
def ml():
    """Cross-section with two aquifers, top of the model at z=0."""
    ml = tfx.ModelXsection(naq=2, tmin=1e-3, tmax=1e2)
    z = [0.0, -5.0, -15.0, -20.0, -40.0]
    tfx.XsectionMaq(
        ml,
        -np.inf,
        0.0,
        z=z,
        kaq=[5.0, 20.0],
        c=[10.0, 100.0],
        Saq=1e-4,
        topboundary="semi",
        tsandhstar=[(0.0, 1.0)],
        name="river",
    )
    tfx.XsectionMaq(
        ml,
        0.0,
        np.inf,
        z=z,
        kaq=[5.0, 20.0],
        c=[500.0, 100.0],
        Saq=1e-4,
        topboundary="semi",
        hsteady=0.0,
        name="hinterland",
    )
    ml.solve(silent=True)
    return ml


@pytest.fixture
def cal(ml):
    """Calibration with three calibration points, two of them at x=20."""
    cal = tf.Calibrate(ml)
    t = np.linspace(0.1, 1.0, 5)
    h = np.zeros_like(t)
    cal.add_head_time_series("a", x=5.0, y=0.0, layer=[0], t=t, h=h)
    cal.add_head_time_series("b_deep", x=20.0, y=0.0, layer=1, t=t, h=h)
    cal.add_steady_head("b_shallow", x=20.0, y=0.0, layer=0, h=0.5)
    return cal


def _xsection(ax):
    """Per label: (x, z, color), and the dotted lines: (x, z, color)."""
    labels = {
        txt.get_text(): (*txt.get_position(), to_rgba(txt.get_color()))
        for txt in ax.texts
    }
    dotted = [
        (line.get_xdata()[0], tuple(line.get_ydata()), to_rgba(line.get_color()))
        for line in ax.lines
        if line.get_linestyle() == ":"
    ]
    return labels, dotted


def test_xsection_color_per_layer_and_fanned_out(cal):
    labels, dotted = _xsection(cal.xsection())
    # alone at its x: label 1 above the top of the model
    assert labels["a"] == (5.0, 1.0, to_rgba("C1"))
    assert (5.0, (-5.0, -15.0), to_rgba("C1")) in dotted
    # same x: the shallowest on the left with its label on top
    assert labels["b_shallow"] == (20.0, 3.0, to_rgba("C1"))
    assert labels["b_deep"] == (21.0, 1.0, to_rgba("C2"))
    assert (21.0, (-20.0, -40.0), to_rgba("C2")) in dotted
    plt.close("all")


def test_xsection_single_color(cal):
    ax = cal.xsection(color="k")
    assert {line.get_color() for line in ax.lines} == {"k"}
    assert {txt.get_color() for txt in ax.texts} == {"k"}
    plt.close("all")


def test_xsection_dx_dz_labels(cal):
    _, ax = plt.subplots()
    assert cal.xsection(ax=ax, labels=False, dx=5.0, dz=4.0) is ax
    assert len(ax.texts) == 0
    _, dotted = _xsection(ax)
    assert (25.0, (-20.0, -40.0), to_rgba("C2")) in dotted
    # the solid line of the shallowest runs up to its label, 1 + dz above the top
    solid = [ln for ln in ax.lines if ln.get_linestyle() == "-"]
    assert (20.0, (5.0, -5.0)) in [
        (ln.get_xdata()[0], tuple(ln.get_ydata())) for ln in solid
    ]
    plt.close("all")


def test_xsection_steady_model_only(ml):
    cal = tf.Calibrate(steady_model=ml.steady)
    cal.add_steady_head("a", x=5.0, y=0.0, layer=1, h=0.5)
    labels, dotted = _xsection(cal.xsection())
    assert labels["a"] == (5.0, 1.0, to_rgba("C2"))
    assert (5.0, (-20.0, -40.0), to_rgba("C2")) in dotted
    plt.close("all")


def test_xsection_fontsize(cal):
    ax = cal.xsection(fontsize=8)
    assert {txt.get_fontsize() for txt in ax.texts} == {8.0}
    default = plt.rcParams["font.size"]
    ax = cal.xsection()
    assert {txt.get_fontsize() for txt in ax.texts} == {default}
    plt.close("all")
