"""1D inhomogeneities.

Cross-section inhomogeneity elements. Used to build cross-section models with
varying aquifer properties or top boundary conditions along a cross-section.

Example::

    XsectionMaq(ml, x1=-np.inf, x2=0, kaq=[10, 1], z=[10, 5, 0], c=[100])
    XsectionMaq(ml, x1=0, x2=np.inf, kaq=[1, 10], z=[10, 5, 0], c=[50])

"""

import warnings

import matplotlib.pyplot as plt
import numpy as np

from timflow.steady.aquifer import AquiferData
from timflow.steady.aquifer_parameters import param_3d, param_maq
from timflow.steady.base_io import store_input
from timflow.steady.constant import ConstantStar
from timflow.steady.linesink1d import FluxDiffLineSink1D, HeadDiffLineSink1D
from timflow.steady.stripareasink import XsectionAreaSinkInhom

__all__ = ["XsectionMaq", "Xsection3D", "Xsection"]


class Xsection(AquiferData):
    """Base class for cross-section inhomogeneities.

    Parameters
    ----------
    model : Model object
        model to which the element is added, usually an instance of ModelXsection
    x1 : float
        left boundary of inhomogeneity (may be -np.inf if extends to infinity)
    x2 : float
        right boundary of inhomogeneity (may be np.inf if extends to infinity)
    kaq : float, array or list
        hydraulic conductivity of each layer from the top down
    c : float, array or list
        resistance of leaky layers from the top down
    z : array or list
        elevation tops and bottoms of the layers from the top down,
        leaky layers may have zero thickness
    poraq : float, array or list
        porosity of aquifers
    porll : float, array or list
        porosity of leaky layers
    ltype : string, array or list
        type of the layers: 'a' for aquifer, 'l' for leaky layer
    hstar : float, optional
        head value above semi-confining top, only read if topboundary='semi'
    N : float, optional
        infiltration rate, only read if topboundary='conf'
    name : string, optional
        name of the inhomogeneity
    npor : float, array or list
        Deprecated, use `poraq` and `porll` instead. Overrides `poraq`/`porll` if
        provided.
    """

    tiny = 1e-12

    def __init__(
        self,
        model,
        x1,
        x2,
        kaq,
        c,
        z,
        poraq,
        porll,
        ltype,
        model3d,
        hstar,
        N,
        name=None,
    ):
        super().__init__(model, kaq, c, z, poraq, porll, ltype, model3d)
        self.x1 = x1
        self.x2 = x2
        self.hstar = hstar
        self.N = N
        self.name = name
        self.inhom_number = self.model.aq.add_inhom(self)
        self.addlinesinks = True  # Set to False not to add line-sinks

    def __repr__(self):
        if self.hstar is not None:
            hstar = f" with h* = {self.hstar}"
        else:
            hstar = ""
        if self.N is not None:
            inf = f" with N = {self.N}"
        else:
            inf = ""

        return (
            f"{self.name}: {self.__class__.__name__} "
            + str([self.x1, self.x2])
            + hstar
            + inf
        )

    def isinside(self, x, y):
        return (x >= self.x1) and (x < self.x2)

    def create_elements(self):
        if (self.x1 == -np.inf) and (self.x2 == np.inf):
            # no reason to add elements, just return current aquifer
            aqin = self.model.aq.find_aquifer_data(0, 0)
        # HeadDiff on right side, FluxDiff on left side
        elif self.x1 == -np.inf:
            xin = self.x2 - self.tiny * abs(self.x2) - self.tiny
            xoutright = self.x2 + self.tiny * abs(self.x2) + self.tiny
            aqin = self.model.aq.find_aquifer_data(xin, 0)
            aqoutright = self.model.aq.find_aquifer_data(xoutright, 0)
            if self.addlinesinks:
                HeadDiffLineSink1D(
                    self.model,
                    self.x2,
                    label=None,
                    aq=aqin,
                    aqin=aqin,
                    aqout=aqoutright,
                )
        elif self.x2 == np.inf:
            xin = self.x1 + self.tiny * abs(self.x1) + self.tiny
            xoutleft = self.x1 - self.tiny * abs(self.x1) - self.tiny
            aqin = self.model.aq.find_aquifer_data(xin, 0)
            aqoutleft = self.model.aq.find_aquifer_data(xoutleft, 0)
            if self.addlinesinks:
                FluxDiffLineSink1D(
                    self.model, self.x1, label=None, aq=aqin, aqin=aqin, aqout=aqoutleft
                )
        else:
            xin = 0.5 * (self.x1 + self.x2)
            xoutleft = self.x1 - self.tiny * abs(self.x1) - self.tiny
            xoutright = self.x2 + self.tiny * abs(self.x2) + self.tiny
            aqin = self.model.aq.find_aquifer_data(xin, 0)
            aqleft = self.model.aq.find_aquifer_data(xoutleft, 0)
            aqright = self.model.aq.find_aquifer_data(xoutright, 0)
            if self.addlinesinks:
                HeadDiffLineSink1D(
                    self.model, self.x2, label=None, aq=aqin, aqin=aqin, aqout=aqright
                )
                FluxDiffLineSink1D(
                    self.model, self.x1, label=None, aq=aqin, aqin=aqin, aqout=aqleft
                )
            if self.N is not None:
                assert aqin.ilap, (
                    "Error: infiltration can only be added if topboundary='conf'"
                )
                self.topbc = XsectionAreaSinkInhom(
                    self.model, self.x1, self.x2, self.N, layer=0
                )

        if aqin.ltype[0] == "l":
            assert self.hstar is not None, "Error: hstar needs to be set"
            c = ConstantStar(self.model, self.hstar, aq=aqin)
            c.inhomelement = True
            self.topbc = c

    def plot(
        self,
        ax=None,
        labels: bool = False,
        params: bool = False,
        names: bool = False,
        fmt: str | None = None,
        units: dict | None = None,
        layer_names: tuple | dict = ("aquifer", "leaky layer"),
        ha: str = "center",
        **kwargs,
    ):
        """Plot the cross-section.

        Parameters
        ----------
        ax : plt.Axes, optional
            Axis to plot the cross-section on. If None, a new axis will be created.
        labels : bool, optional
            If True, add layer-name labels.
        params : bool, optional
            If True, add parameter labels.
        names : bool, optional
            If True, add inhomogeneity names.
        fmt : str
            format string for parameters
        units : dict, optional
            Dictionary with units for parameters, only used if params is True.
            Use timflow parameter names as keys e.g.
            {"kaq": "m/d", "c": "d"}.
        layer_names : tuple or dict, optional
            names for aquifers and leaky layers, default is ('aquifer', 'leaky layer').
            If a dict is provided, it maps layer type and number to a name,
            e.g. {'aquifer 0': 'top aquifer', 'leaky layer 1': 'clay layer'
        ha : str, optional
            Horizontal alignment for parameter labels. Defaults to "center".
        """
        if ax is None:
            _, ax = plt.subplots(1, 1, figsize=(8, 4))

        if "x1" in kwargs:
            x1 = kwargs.pop("x1")
            if np.isfinite(self.x1):
                x1 = max(x1, self.x1)
            elif not np.isfinite(x1):
                x1 = self.x2 - 100.0 if np.isfinite(self.x2) else -100.0
        elif np.isfinite(self.x1):
            x1 = self.x1
        else:
            x1 = self.x2 - 100.0

        if "x2" in kwargs:
            x2 = kwargs.pop("x2")
            if np.isfinite(self.x2):
                x2 = min(x2, self.x2)
            elif not np.isfinite(x2):
                x2 = self.x1 + 100.0 if np.isfinite(self.x1) else 100.0
        elif np.isfinite(self.x2):
            x2 = self.x2
        else:
            x2 = self.x1 + 100.0

        # final trap for infinite domains
        if np.isinf(x1):
            x1 = -100.0
        if np.isinf(x2):
            x2 = 100.0

        if self.x1 > x2 or self.x2 < x1:
            # do nothing, inhom is outside the window
            return ax

        r = x2 - x1
        r0 = x1

        if fmt is None:
            fmt = ""

        if labels or params:
            lli = 1 if self.ltype[0] == "a" else 0
            aqi = 0
        else:
            lli = None
            aqi = None

        if names:
            ax.text(
                r0 + 0.5 * r,
                0.95,
                self.name,
                ha="center",
                va="center",
                fontsize=10,
                transform=ax.get_xaxis_transform(),
            )

        if params and (units is not None):
            kh_unitstr = f" {units['kaq']}" if "kaq" in units else ""
            c_unitstr = f" {units['c']}" if "c" in units else ""
        else:
            kh_unitstr = ""
            c_unitstr = ""

        for i in range(self.nlayers):
            if self.ltype[i] == "l":
                ax.fill_between(
                    x=[r0, r0 + r],
                    y1=self.z[i + 1],
                    y2=self.z[i],
                    color=[0.8, 0.8, 0.8],
                )
                if labels:
                    if isinstance(layer_names, tuple):
                        llname = f"{layer_names[1]} {lli}"
                    elif isinstance(layer_names, dict):
                        llname = f"leaky layer {lli}"
                        llname = layer_names.get(llname, llname)
                    else:
                        llname = f"leaky layer {lli}"
                    ax.text(
                        r0 + 0.5 * r if not params else r0 + 0.25 * r,
                        np.mean(self.z[i : i + 2]),
                        llname,
                        ha="center",
                        va="center",
                    )
                if params:
                    paramtxt = f"$c$ = {self.c[lli]:{fmt}}" + c_unitstr
                    ax.text(
                        r0 + 0.75 * r if labels else r0 + 0.5 * r,
                        np.mean(self.z[i : i + 2]),
                        paramtxt,
                        ha=ha,
                        va="center",
                    )
                if labels or params:
                    lli += 1

            if labels and self.ltype[i] == "a":
                if isinstance(layer_names, tuple):
                    aqname = f"{layer_names[0]} {aqi}"
                elif isinstance(layer_names, dict):
                    aqname = f"aquifer {aqi}"
                    aqname = layer_names.get(aqname, aqname)
                else:
                    aqname = f"aquifer {aqi}"
                ax.text(
                    r0 + 0.5 * r if not params else r0 + 0.25 * r,
                    np.mean(self.z[i : i + 2]),
                    aqname,
                    ha="center",
                    va="center",
                )
            if params and self.ltype[i] == "a":
                paramtxt = f"$k_h$ = {self.kaq[aqi]:{fmt}}" + kh_unitstr
                ax.text(
                    r0 + 0.75 * r if labels else r0 + 0.5 * r,
                    np.mean(self.z[i : i + 2]),
                    paramtxt,
                    ha=ha,
                    va="center",
                )
            if (labels or params) and self.ltype[i] == "a":
                aqi += 1

        for i in range(1, self.nlayers):
            if self.ltype[i] == "a" and self.ltype[i - 1] == "a":
                ax.fill_between(
                    x=[r0, r0 + r],
                    y1=self.z[i],
                    y2=self.z[i],
                    color=[0.8, 0.8, 0.8],
                )
        ax.hlines(self.z[0], xmin=r0, xmax=r0 + r, color="k", lw=0.75)
        ax.hlines(self.z[-1], xmin=r0, xmax=r0 + r, color="k", lw=3.0)

        # if hstar is not None, N is taken care of by the AreaSinkInhom element.
        if self.hstar is not None:
            ax.plot([r0, r0 + r], [self.hstar, self.hstar], color="C0", lw=2.0, zorder=5)

        ax.set_ylabel("elevation")
        return ax


@store_input
class XsectionMaq(Xsection):
    """Cross-section inhomogeneity for a multi-aquifer sequence.

    Parameters
    ----------
    model : Model object
        model to which the element is added
    x1 : float
        left boundary of inhomogeneity (may be -np.inf if extends to infinity)
    x2 : float
        right boundary of inhomogeneity (may be np.inf if extends to infinity)
    kaq : float, array or list
        hydraulic conductivity of each aquifer from the top down
        if float, hydraulic conductivity is the same in all aquifers
    z : array or list
        elevation tops and bottoms of the aquifers from the top down
        leaky layers may have zero thickness
        if topboundary='conf': length is 2 * number of aquifers
        if topboundary='semi': length is 2 * number of aquifers + 1 as top
        of leaky layer on top of systems needs to be specified
    c : float, array or list
        resistance of leaky layers from the top down
        if float, resistance is the same for all leaky layers
        if topboundary='conf': length is number of aquifers - 1
        if topboundary='semi': length is number of aquifers
    poraq : float, array or list
        porosity of aquifers and leaky layers from the top down
        if float, porosity is the same for all layers
    porll : float, array or list
        porosity of leaky layers from the top down
        if float, porosity is the same for all leaky layers
    topboundary : string, 'conf' or 'semi' (default is 'conf')
        indicating whether the top is confined ('conf') or
        semi-confined ('semi')
    hstar : float or None (default is None)
        head value above semi-confining top, only read if topboundary='semi'
    N : float (default is None)
        infiltration rate, only read if topboundary='conf'
    npor : float, array or list, optional
        Deprecated, use `poraq` and `porll` instead. Overrides `poraq`/`porll` if
        provided.
    """

    def __init__(
        self,
        model,
        x1,
        x2,
        kaq=1,
        z=None,
        c=None,
        poraq=0.3,
        porll=0.3,
        topboundary="conf",
        hstar=None,
        N=None,
        name=None,
        npor=None,
    ):
        self.topboundary = topboundary
        if c is None:
            c = []
        if z is None:
            z = [1, 0]
        kaq, c, poraq, porll, ltype = param_maq(
            kaq, z, c, poraq, porll, topboundary, npor=npor
        )
        model3d = False
        super().__init__(
            model, x1, x2, kaq, c, z, poraq, porll, ltype, model3d, hstar, N, name=name
        )


@store_input
class Xsection3D(Xsection):
    """Cross-section inhomogeneity consisting of stacked aquifer layers.

    The resistance between the layers is computed from the vertical hydraulic
    conductivity of the layers.

    Parameters
    ----------
    model : Model object
        model to which the element is added
    x1 : float
        left boundary of inhomogeneity (may be -np.inf if extends to infinity)
    x2 : float
        right boundary of inhomogeneity (may be np.inf if extends to infinity)
    kaq : float, array or list
        hydraulic conductivity of each layer from the top down
        if float, hydraulic conductivity is the same in all aquifers
    z : array or list
        elevation of top of system followed by bottoms of all layers
        from the top down
        bottom of layer is automatically equal to top of layer below it
        if topboundary='conf': length is number of layers + 1
        if topboundary='semi': length is number of layers + 2 as top
        of leaky layer on top of systems needs to be specified
    kzoverkh : float
        vertical anisotropy ratio vertical k divided by horizontal k
        if float, value is the same for all layers
        length is number of layers
    poraq : float, array or list
        porosity of aquifers and leaky layers
    porll : float, array or list
        porosity of leaky layers
    topboundary : string, 'conf' or 'semi' (default is 'conf')
        indicating whether the top is confined ('conf') or
        semi-confined ('semi')
    topres : float
        resistance of top semi-confining layer, only read if topboundary='semi'
    topthick: float
        thickness of top semi-confining layer, only read if topboundary='semi'
    hstar : float or None (default is None)
        head value above semi-confining top, only read if topboundary='semi'
    N : float (default is None)
        infiltration rate, only read if topboundary='conf'
    name : string, optional
        name of the inhomogeneity
    npor : float, array or list, optional
        Deprecated, use `poraq` and `porll` instead. Overrides `poraq`/`porll` if
        provided.
    """

    def __init__(
        self,
        model,
        x1,
        x2,
        kaq,
        z=None,
        kzoverkh=1,
        poraq=0.3,
        porll=0.3,
        topboundary="conf",
        hstar=None,
        topres=None,
        topthick=0.0,
        N=None,
        name=None,
        npor=None,
    ):
        self.topboundary = topboundary
        if z is None:
            z = [1, 0]
        kaq, kzoverkh, c, poraq, porll, ltype = param_3d(
            kaq, z, kzoverkh, poraq, porll, topboundary, topres, npor=npor
        )
        if topboundary.startswith("sem"):
            z = np.hstack((z[0] + topthick, z))
        model3d = True
        super().__init__(
            model, x1, x2, kaq, c, z, poraq, porll, ltype, model3d, hstar, N, name=name
        )
        self.kzoverkh = kzoverkh


class StripInhom(Xsection):
    def __init__(
        self, model, x1, x2, kaq, c, z, poraq, porll, ltype, hstar, N, name=None
    ):
        warnings.warn(
            "'StripInhom' is deprecated and has been renamed to 'Xsection'",
            DeprecationWarning,
            stacklevel=2,
        )
        super().__init__(
            model, x1, x2, kaq, c, z, poraq, porll, ltype, hstar, N, name=name
        )


@store_input
class StripInhomMaq(XsectionMaq):
    def __init__(
        self,
        model,
        x1,
        x2,
        kaq=1,
        z=None,
        c=None,
        poraq=0.3,
        porll=0.3,
        topboundary="conf",
        hstar=None,
        N=None,
        name=None,
        npor=None,
    ):
        warnings.warn(
            "'StripInhomMaq' is deprecated and has been renamed to 'XsectionMaq'",
            DeprecationWarning,
            stacklevel=2,
        )
        super().__init__(
            model,
            x1,
            x2,
            kaq,
            z,
            c,
            poraq,
            porll,
            topboundary,
            hstar,
            N,
            name,
            npor=npor,
        )


@store_input
class StripInhom3D(Xsection3D):
    def __init__(
        self,
        model,
        x1,
        x2,
        kaq,
        z=None,
        kzoverkh=1,
        poraq=0.3,
        porll=0.3,
        topboundary="conf",
        hstar=None,
        topres=None,
        topthick=0.0,
        N=None,
        name=None,
        npor=None,
    ):
        warnings.warn(
            "'StripInhom3D' is deprecated and has been renamed to 'Xsection3D'",
            DeprecationWarning,
            stacklevel=2,
        )
        super().__init__(
            model,
            x1,
            x2,
            kaq,
            z,
            kzoverkh,
            poraq,
            porll,
            topboundary,
            hstar,
            topres,
            topthick,
            N,
            name,
            npor=npor,
        )
