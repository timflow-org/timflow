"""Parameter helpers for aquifer models.

Utilities to compute derived parameters for multi-layer and 3D aquifer setups.
"""

import numpy as np

from timflow.utils import _atleast_1d_float, _broadcast, _resolve_porosity


def param_maq(kaq, z, c, poraq=0.3, porll=0.3, top="conf", npor=None):
    """Compute the parameters for a ModelMaq from user input.

    Parameters
    ----------
    kaq : float or array of floats
        Hydraulic conductivity of the aquifer(s).
    z : float or array of floats
        Elevations of the tops of the layers.
    c : float or array of floats
        Resistance of the leaky layers.
    poraq : float or array of floats
        Porosity of the aquifer(s).
    porll : float or array of floats
        Porosity of the leaky layers.
    top : string
        'conf' for confined aquifer on top, 'semi' for semi-confined aquifer on top.
    npor : float or array of floats, optional
        Deprecated, use `poraq` and `porll` instead. Overrides `poraq`/`porll` if
        provided.

    Returns
    -------
    kaq : array of floats
        Hydraulic conductivity of the aquifer(s).
    c : array of floats
        Resistance of the leaky layers.
    poraq : float or array of floats
        Porosity of the aquifer(s).
    porll : float or array of floats
        Porosity of the leaky layers.
    ltype : array of strings
        Type of each layer: 'a' for aquifer, 'l' for leaky layer.
    """
    kaq = _atleast_1d_float(kaq)
    z = _atleast_1d_float(z)
    c = _atleast_1d_float(c)
    if top.startswith("con"):
        assert len(z) % 2 == 0, (
            "Error: length of z must be 2 * number of aquifers "
            "when the top boundary is confined"
        )
        naq = len(z) // 2
        ltype = np.array(list((naq - 1) * "al" + "a"))
        nll = naq - 1  # leaky layers between the aquifers
    else:  # leaky layer on top
        assert len(z) % 2 == 1, (
            "Error: length of z must be 2 * number of aquifers + 1 "
            "when the top boundary is leaky"
        )
        naq = (len(z) - 1) // 2
        ltype = np.array(list(naq * "la"))
        nll = naq
    kaq = _broadcast(kaq, naq, "kaq")
    c = _broadcast(c, nll, "c")
    H = z[:-1] - z[1:]
    assert np.all(H >= 0), "Error: not all layer thicknesses are non-negative " + str(H)
    poraq, porll = _resolve_porosity(poraq, porll, npor, ltype)
    poraq = _broadcast(poraq, naq, "poraq")
    porll = _broadcast(porll, nll, "porll")
    if top.startswith("con"):
        # the confined top boundary acts as a leaky layer with huge resistance
        c = np.hstack((1e100, c))
        porll = np.hstack((1.0, porll))  # dummy porosity of the top boundary
    return kaq, c, poraq, porll, ltype


def param_3d(kaq, z, kzoverkh, poraq=0.3, porll=0.3, top="conf", topres=0, npor=None):
    """Computes the parameters for a ModelBase from input for Model3D.

    Parameters
    ----------
    kaq : float or array of floats
        Hydraulic conductivity of the aquifer(s).
    z : float or array of floats
        Elevations of the tops of the layers.
    kzoverkh : float or array of floats
        Vertical to horizontal hydraulic conductivity ratio of the aquifer(s).
    poraq : float or array of floats
        Porosity of the aquifer layers.
    porll : float or array of floats
        Porosity of the leaky layers.
    top : string
        'conf' for confined aquifer on top, 'semi' for semi-confined aquifer on top.
    topres : float
        Resistance of the top leaky layer when top is 'semi'.
    npor : float or array of floats, optional
        Deprecated, use `poraq` and `porll` instead. Overrides `poraq`/`porll` if
        provided.

    Returns
    -------
    kaq : array of floats
        Hydraulic conductivity of each layer (length naq).
    kzoverkh : array of floats
        Vertical to horizontal conductivity ratio of each layer (length naq).
    c : array of floats
        Resistance between consecutive layers, including the top boundary
        (1e100 for a confined top).
    poraq : array of floats
        Porosity of each aquifer layer (length naq).
    porll : array of floats
        Porosity of each leaky layer, including a dummy entry for a confined
        top (length naq).
    ltype : array of strings
        Type of each layer: 'a' for aquifer, 'l' for leaky layer.
    """
    kaq = _atleast_1d_float(kaq)
    z = _atleast_1d_float(z)
    kzoverkh = _atleast_1d_float(kzoverkh)
    naq = len(z) - 1
    if top.startswith("con"):
        ltype = np.array(naq * ["a"])
        nll = naq - 1  # resistances between the layers
    elif top.startswith("sem"):
        ltype = np.hstack(("l", naq * ["a"]))
        nll = naq  # top leaky layer plus the resistances between the layers
    else:
        raise ValueError("Error: top must be 'conf' or 'semi'")
    kaq = _broadcast(kaq, naq, "kaq")
    kzoverkh = _broadcast(kzoverkh, naq, "kzoverkh")
    H = z[:-1] - z[1:]
    assert np.all(H >= 0), "Error: not all layer thicknesses are non-negative " + str(H)
    poraq, porll = _resolve_porosity(poraq, porll, npor, ltype)
    poraq = _broadcast(poraq, naq, "poraq")
    porll = _broadcast(porll, nll, "porll")
    # resistance between consecutive layers from the vertical conductivity
    c = 0.5 * H[:-1] / (kzoverkh[:-1] * kaq[:-1]) + 0.5 * H[1:] / (kzoverkh[1:] * kaq[1:])
    if top.startswith("con"):
        c = np.hstack((1e100, c))
        porll = np.hstack((1.0, porll))  # dummy porosity of the top boundary
    else:  # semi-confined: add the resistance of the top leaky layer
        c = np.hstack((topres + 0.5 * H[0] / (kzoverkh[0] * kaq[0]), c))
    return kaq, kzoverkh, c, poraq, porll, ltype
