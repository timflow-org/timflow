"""Parameter helpers for transient aquifer models.

Utilities to compute derived parameters for multi-layer and 3D aquifer setups
for transient flow simulations.
"""

import numpy as np

from timflow.utils import _atleast_1d_float, _broadcast


def param_maq(
    kaq=[1],
    z=[1, 0],
    c=[],
    Saq=[0.001],
    Sll=[0],
    leffaq=0,
    leffll=0,
    poraq=[0.3],
    porll=[0.3],
    topboundary="conf",
    phreatictop=False,  # deprecated
):
    """Compute the parameters for a TimModel from input for a maq model.

    Parameters
    ----------
    kaq : float or array of floats
        Hydraulic conductivity of the aquifer(s).
    z : float or array of floats
        Elevations of the tops of the layers.
    c : float or array of floats
        Resistance of the leaky layers between the aquifers.
    Saq : float or array of floats
        Specific storage of the aquifer(s).
    Sll : float or array of floats
        Specific storage of the leaky layers.
    leffaq : float or array of floats
        Loading efficiency of the aquifers. Forced to zero when the top
        boundary is confined or phreatic.
    leffll : float or array of floats
        Loading efficiency of the leaky layers. Forced to zero when the top
        boundary is confined or phreatic.
    poraq : float or array of floats
        Porosity of the aquifer(s).
    porll : float or array of floats
        Porosity of the leaky layers.
    topboundary : string
        'conf' or 'phr' for a confined or phreatic aquifer on top, any other
        value for a leaky layer on top.
    phreatictop : bool, optional
        Deprecated, not used.

    Returns
    -------
    kaq : array of floats
        Hydraulic conductivity of each aquifer (length naq).
    Haq : array of floats
        Thickness of each aquifer (length naq).
    Hll : array of floats
        Thickness of each leaky layer, including a dummy top entry when the
        top boundary is confined (length naq).
    c : array of floats
        Resistance of each leaky layer, including 1e100 for a confined top
        (length naq).
    Saq : array of floats
        Specific storage of each aquifer (length naq).
    Sll : array of floats
        Specific storage of each leaky layer, including a dummy top entry
        (length naq).
    leffaq : array of floats
        Loading efficiency of each aquifer (length naq).
    leffll : array of floats
        Loading efficiency of each leaky layer (length naq).
    poraq : array of floats
        Porosity of each aquifer (length naq).
    porll : array of floats
        Porosity of each leaky layer, including a dummy top entry
        (length naq).
    ltype : array of strings
        Type of each layer: 'a' for aquifer, 'l' for leaky layer.
    """
    z = _atleast_1d_float(z)
    kaq = _atleast_1d_float(kaq)
    Saq = _atleast_1d_float(Saq)
    poraq = _atleast_1d_float(poraq)
    c = _atleast_1d_float(c)
    Sll = _atleast_1d_float(Sll)
    porll = _atleast_1d_float(porll)
    leffaq = _atleast_1d_float(leffaq)
    leffll = _atleast_1d_float(leffll)
    H = z[:-1] - z[1:]
    assert np.all(H >= 0), "Error: Not all layer thicknesses are non-negative" + str(H)
    if topboundary[:3] == "con" or topboundary[:3] == "phr":
        assert len(z) % 2 == 0, (
            "Error: Length of z must be 2 * number of aquifers "
            "when topboundary is confined in MaqModel"
        )
        naq = int(len(z) / 2)
        kaq = _broadcast(kaq, naq, "kaq")
        Saq = _broadcast(Saq, naq, "Saq")
        poraq = _broadcast(poraq, naq, "poraq")
        c = _broadcast(c, naq - 1, "c")
        Sll = _broadcast(Sll, naq - 1, "Sll")
        porll = _broadcast(porll, naq - 1, "porll")
        leffaq = np.zeros(naq)  # always 0.0, regardless of user input
        leffll = np.zeros(naq)  # always 0.0, regardless of user input
        Haq = H[::2]
        assert np.all(Haq > 0), "Error: Some thicknesses of aquifer layers are negative"
        Hll = H[1::2]
        Hll = np.maximum(Hll, 1e-20)  # make sure none are negative
        assert np.all(Hll > 0), "Error: Some thicknesses of leaky layers are negative"
        c = np.hstack((1e100, c))
        Sll = np.hstack((1e-20, Sll))
        Hll = np.hstack((1e-20, Hll))
        porll = np.hstack((1e-20, porll))
        # layertype
        nlayers = len(z) - 1
        ltype = np.array(nlayers * ["a"])
        ltype[1::2] = "l"
    else:  # leaky layers on top
        assert len(z) % 2 == 1, (
            "Error: Length of z must be 2 * number of aquifers + 1 "
            "when topboundary is leaky in ModelMaq"
        )
        naq = int((len(z) - 1) / 2)
        kaq = _broadcast(kaq, naq, "kaq")
        Saq = _broadcast(Saq, naq, "Saq")
        poraq = _broadcast(poraq, naq, "poraq")
        c = _broadcast(c, naq, "c")
        Sll = _broadcast(Sll, naq, "Sll")
        porll = _broadcast(porll, naq, "porll")
        leffaq = _broadcast(leffaq, naq, "leffaq")
        leffll = _broadcast(leffll, naq, "leffll")
        Haq = H[1::2]
        Hll = H[::2]
        # layertype
        nlayers = len(z) - 1
        ltype = np.array(nlayers * ["a"])
        ltype[0::2] = "l"
    return kaq, Haq, Hll, c, Saq, Sll, leffaq, leffll, poraq, porll, ltype


def param_3d(
    kaq=[1],
    z=[1, 0],
    Saq=[0.001],
    kzoverkh=1,
    leffaq=0,
    leffll=0,
    poraq=0.3,
    phreatictop=False,
    topboundary="conf",
    topres=0,
    topthick=0,
    topSll=0,
    toppor=0.3,
):
    """Compute the parameters for a TimModel from input for a 3D model.

    Parameters
    ----------
    kaq : float or array of floats
        Hydraulic conductivity of each layer (length naq).
    z : float or array of floats
        Elevations of the tops of the layers (length naq + 1).
    Saq : float or array of floats
        Specific storage of each aquifer layer.
    kzoverkh : float or array of floats
        Vertical to horizontal hydraulic conductivity ratio of each layer.
    leffaq : float or array of floats
        Loading efficiency of the aquifers.
    leffll : float or array of floats
        Loading efficiency of the leaky layers.
    poraq : float or array of floats
        Porosity of each aquifer layer.
    phreatictop : bool, optional
        Deprecated, not used.
    topboundary : string
        'conf' for a confined top, 'semi' or 'lea' for a semi-confined or
        leaky top.
    topres : float
        Resistance of the top boundary, only read for a semi-confined or
        leaky top.
    topthick : float
        Thickness of the top boundary, only read for a semi-confined or
        leaky top.
    topSll : float
        Specific storage of the top boundary, only read for a semi-confined
        or leaky top.
    toppor : float
        Porosity of the top boundary, only read for a semi-confined or
        leaky top.

    Returns
    -------
    kaq : array of floats
        Hydraulic conductivity of each layer (length naq).
    Haq : array of floats
        Thickness of each layer (length naq).
    Hll : array of floats
        Thickness of each leaky layer between the aquifers, with the top
        boundary thickness in the first entry for a semi-confined or leaky
        top (length naq).
    c : array of floats
        Resistance between consecutive layers, including the top boundary
        (1e100 for a confined top) (length naq).
    Saq : array of floats
        Specific storage of each aquifer layer (length naq).
    Sll : array of floats
        Specific storage of each leaky layer, with the top boundary value in
        the first entry for a semi-confined or leaky top (length naq).
    leffaq : array of floats
        Loading efficiency of each aquifer (length naq).
    leffll : array of floats
        Loading efficiency of each leaky layer (length naq).
    poraq : array of floats
        Porosity of each aquifer layer (length naq).
    porll : array of floats
        Porosity of each leaky layer, with the top boundary porosity in the
        first entry for a semi-confined or leaky top (length naq).
    ltype : array of strings
        Type of each layer: 'a' for aquifer, 'l' for leaky layer.
    z : array of floats
        Elevations of the tops of the layers, with the top of the top
        boundary prepended for a semi-confined or leaky top.

    Notes
    -----
    For a semi-confined or leaky top, the top resistance `c[0]` is set to
    `topres` only. The steady `param_3d` additionally adds half the vertical
    resistance of the top aquifer layer; this difference is kept
    intentionally and will be resolved in a separate issue.
    """
    kaq = _atleast_1d_float(kaq)
    z = _atleast_1d_float(z)
    naq = len(z) - 1
    kaq = _broadcast(kaq, naq, "kaq")
    Saq = _broadcast(Saq, naq, "Saq")
    kzoverkh = _broadcast(kzoverkh, naq, "kzoverkh")
    leffaq = _broadcast(leffaq, naq, "leffaq")
    leffll = _broadcast(leffll, naq, "leffll")
    poraq = _broadcast(poraq, naq, "poraq")
    Haq = z[:-1] - z[1:]
    assert np.all(Haq >= 0), "Error: Not all layers thicknesses are non-negative " + str(
        Haq
    )
    # resistance between consecutive layers from the vertical conductivity
    c = 0.5 * Haq[:-1] / (kzoverkh[:-1] * kaq[:-1]) + 0.5 * Haq[1:] / (
        kzoverkh[1:] * kaq[1:]
    )
    c = np.hstack((1e100, c))
    Hll = 1e-20 * np.ones(len(c))
    Sll = 1e-20 * np.ones(len(c))
    porll = np.zeros(len(c))
    nlayers = len(z) - 1
    ltype = np.array(nlayers * ["a"])
    if (topboundary[:3] == "sem") or (topboundary[:3] == "lea"):
        # top resistance is topres only; the steady param_3d also adds half
        # the vertical resistance of the top layer here (separate issue)
        c[0] = np.max([1e-20, topres])
        Hll[0] = np.max([1e-20, topthick])
        Sll[0] = np.max([1e-20, topSll])
        porll[0] = toppor
        ltype = np.hstack(("l", ltype))
        z = np.hstack((z[0] + topthick, z))
    return kaq, Haq, Hll, c, Saq, Sll, leffaq, leffll, poraq, porll, ltype, z
