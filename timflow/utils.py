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
import numpy as np


def parse_layers_for_string_element(
    layers: int | list | np.ndarray, nelem: int
) -> list | np.ndarray:
    """Parse layer indices for a string element.

    A scalar integer, flat list/tuple, or one-dimensional integer array is
    broadcast to every child. A two-dimensional integer array or nested
    list/tuple supplies one row per child; nested rows may have unequal lengths.
    A flat sequence is always a single layer set to broadcast, even when its
    length equals ``nelem``. To assign one layer per child, use nested
    single-item rows such as ``[[0], [1]]``.

    Layer lists and per-child rows must not be empty. Nested lists must contain
    exactly one row per child.

    Parameters
    ----------
    layers : int, list, tuple, or numpy.ndarray
        The layer indices to be parsed.
    nelem : int
        The number of children.

    Returns
    -------
    list, tuple, or numpy.ndarray
        Equal-length rows are returned as a two-dimensional array. Unequal-length
        rows are returned as the original nested list or tuple.

    Raises
    ------
    ValueError
        If a layer list or row is empty, or a nested list or two-dimensional
        array has the wrong number of rows.
    """
    # Integer: broadcast one layer to every child.
    if isinstance(layers, (int, np.integer)):
        layers = layers * np.ones((nelem, 1), dtype=int)
    # List or tuple: flat layer set or nested per-child layer sets.
    elif isinstance(layers, (list, tuple)):
        if not layers:
            raise ValueError("layers must not be empty")
        if isinstance(layers[0], (list, tuple, np.ndarray)):
            # Nested per-child layer sets.
            if len(layers) != nelem:
                raise ValueError(f"layers must have {nelem} rows, got {len(layers)}")
            if any(len(row) == 0 for row in layers):
                raise ValueError("layer rows must not be empty")
            # Try rectangular per-child rows; ragged rows remain unchanged.
            try:
                nlayers = max(len(row) for row in layers)
                layers = np.array(layers) * np.ones((nelem, nlayers), dtype=int)
            except ValueError:  # rows of different sizes
                pass
        else:
            # Flat layer set: broadcast to every child.
            layers = np.atleast_1d(layers) * np.ones((nelem, 1), dtype=int)
    # Array: broadcast one-dimensional input or use per-child rows.
    elif isinstance(layers, np.ndarray):
        if layers.size == 0:
            raise ValueError("layers must not be empty")
        if layers.ndim == 1:
            layers = layers * np.ones((nelem, layers.shape[0]), dtype=int)
        else:
            if layers.shape[0] != nelem:
                raise ValueError(
                    f"layers array must have {nelem} rows, got shape {layers.shape}"
                )
    return layers
