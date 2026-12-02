import numpy as np
import pytest

import timflow.steady as tfs


@pytest.mark.parametrize(
    ("width", "effective_width"),
    [(3.0, [3.0, 3.0]), ("H", [2.0, 4.0]), ("2H", [4.0, 8.0])],
)
def test_river1d_head_drop_uses_resistance_per_width(width, effective_width):
    model = tfs.ModelMaq(
        kaq=[1, 2], z=[10, 9, 7, 6, 2], c=[120, 80], topboundary="semi", hstar=6
    )
    river = tfs.River1D(model, xls=0, hls=[2, 3], res=12, wh=width, layers=[0, 1])
    model.solve(silent=True)

    head_drop = model.head(0, 0) - river.hc
    expected = river.discharge() * river.res / np.asarray(effective_width)
    np.testing.assert_allclose(head_drop, expected, rtol=1e-10, atol=1e-12)
