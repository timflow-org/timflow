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
        If a layer list or row is empty, or a nested list has the wrong number
        of rows.
    """
    # Integer: broadcast one layer to every child.
    if isinstance(layers, (int, np.integer)):
        layers = layers * np.ones((nelem, 1), dtype=int)
    # List or tuple: flat layer set or nested per-child layer sets.
    elif isinstance(layers, (list, tuple)):
        if not layers:
            raise ValueError("layers must not be empty")
        if isinstance(layers[0], (list, tuple, np.ndarray)):
            if len(layers) != nelem:
                raise ValueError(f"layers must have {nelem} rows, got {len(layers)}")
            if any(len(row) == 0 for row in layers):
                raise ValueError("layer rows must not be empty")
        # Try rectangular per-child rows; ragged rows remain unchanged.
        try:
            nlayers = max(len(layers[i]) for i in range(nelem))
            layers = np.array(layers) * np.ones((nelem, nlayers), dtype=int)
        except ValueError:  # list/tuple of different size lists/tuples
            pass
        except TypeError:  # list/tuple of int
            layers = np.atleast_1d(layers) * np.ones((nelem, 1), dtype=int)
    # Array: broadcast one-dimensional input or use per-child rows.
    elif isinstance(layers, np.ndarray):
        if layers.size == 0:
            raise ValueError("layers must not be empty")
        if layers.ndim == 1:
            layers = layers * np.ones((nelem, layers.shape[0]), dtype=int)
        else:
            assert layers.shape[0] == nelem, (
                "layers array must be shape (nelements, nlayers)"
            )
    return layers
