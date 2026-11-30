import warnings

import numpy as np


def _atleast_1d_float(x):
    """Return `x` as a 1D float array."""
    return np.atleast_1d(x).astype("d")


def _broadcast(param, n, name):
    """Return `param` as a float array of length `n`.

    A single value is broadcast to all `n` entries.
    """
    param = _atleast_1d_float(param)
    if len(param) == 1:
        param = np.full(n, param[0])
    assert len(param) == n, (
        f"Error: length of {name} needs to be 1 or {n}, got {len(param)}"
    )
    return param


def _resolve_porosity(poraq, porll, npor, ltype):
    """Resolve `poraq` and `porll`, honoring the deprecated `npor`.

    A scalar `npor` is used for both aquifers and leaky layers. An array
    `npor` with one value per layer overrides `poraq` and `porll` and is
    split by layer type.
    """
    poraq = _atleast_1d_float(poraq)
    porll = _atleast_1d_float(porll)
    if npor is None:
        return poraq, porll
    warnings.warn(
        "The 'npor' parameter is deprecated and will be removed in a future "
        "version. Use 'poraq' and 'porll' instead.",
        DeprecationWarning,
        stacklevel=3,
    )
    npor = _atleast_1d_float(npor)
    if len(npor) == 1:
        return npor.copy(), npor.copy()
    assert len(npor) == len(ltype), (
        f"Error: length of npor needs to be 1 or {len(ltype)} "
        f"(the number of layers), got {len(npor)}"
    )
    poraq = npor[ltype == "a"]
    porll_layers = npor[ltype == "l"]
    if len(porll_layers) > 0:
        porll = porll_layers
    return poraq, porll
