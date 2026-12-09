"""Line-doublet elements.

Implements line doublets used to model barriers.

Example::

    ImpLineDoublet(ml, x1=-10, y1=0, x2=10, y2=0, layers=0)
"""

import warnings

import matplotlib.pyplot as plt
import numpy as np

from timflow.bessel.besselnumba import disbesldv, potbesldv
from timflow.steady.base_io import store_input
from timflow.steady.controlpoints import controlpoints
from timflow.steady.element import Element
from timflow.steady.equation import DisvecEquation, LeakyWallEquation
from timflow.utils import parse_layers_for_string_element

__all__ = [
    "ImpermeableWall",
    "ImpermeableWallString",
    "LeakyWall",
    "LeakyWallString",
    "ImpLineDoublet",
    "ImpLineDoubletString",
    "LeakyLineDoublet",
    "LeakyLineDoubletString",
]


class LineDoubletHoBase(Element):
    def __init__(
        self,
        model,
        x1=-1,
        y1=0,
        x2=1,
        y2=0,
        delp=0.0,
        res=0.0,
        layers=0,
        order=0,
        name="LineDoubletHoBase",
        label=None,
        addtomodel=True,
        aq=None,
        zcinout=None,
    ):
        Element.__init__(
            self, model, nparam=1, nunknowns=0, layers=layers, name=name, label=label
        )
        self.x1 = float(x1)
        self.y1 = float(y1)
        self.x2 = float(x2)
        self.y2 = float(y2)
        self.delp = np.atleast_1d(delp).astype("d")
        self.res = np.atleast_1d(res).astype("d")
        self.order = order
        self.nparam = self.nlayers * (self.order + 1)
        self.addtomodel = addtomodel
        if addtomodel:
            self.model.add_element(self)
        self.aq = aq
        self.zcinout = zcinout

    def __repr__(self):
        return (
            self.name
            + " from "
            + str((self.x1, self.y1))
            + " to "
            + str((self.x2, self.y2))
        )

    def initialize(self):
        self.ncp = self.order + 1
        self.z1 = self.x1 + 1j * self.y1
        self.z2 = self.x2 + 1j * self.y2
        self.L = np.abs(self.z1 - self.z2)
        self.thetaNormOut = np.arctan2(self.y2 - self.y1, self.x2 - self.x1) - np.pi / 2.0
        self.cosnorm = np.cos(self.thetaNormOut) * np.ones(self.ncp)
        self.sinnorm = np.sin(self.thetaNormOut) * np.ones(self.ncp)
        #
        self.xc, self.yc = controlpoints(self.ncp, self.z1, self.z2, eps=0)
        if self.zcinout is not None:
            self.xcin, self.ycin = controlpoints(
                self.ncp, self.zcinout[0], self.zcinout[1], eps=0
            )
            self.xcout, self.ycout = controlpoints(
                self.ncp, self.zcinout[2], self.zcinout[3], eps=0
            )
        else:
            self.xcin, self.ycin = controlpoints(self.ncp, self.z1, self.z2, eps=1e-6)
            self.xcout, self.ycout = controlpoints(self.ncp, self.z1, self.z2, eps=-1e-6)
        if self.aq is None:
            self.aq = self.model.aq.find_aquifer_data(self.xc[0], self.yc[0])
        self.resfac = self.aq.Haq[self.layers] / self.res
        if self.addtomodel:
            self.aq.add_element(self)
        self.parameters = np.empty((self.nparam, 1))
        # Not sure if this needs to be here
        self.parameters[:, 0] = self.delp

    def potinf(self, x, y, aq=None):
        """Can be called with only one x,y value.

        Returns
        -------
        array
            (nparam, self.aq.naq) with order
            order 0, layer[0]
            order 0, layer[1]
            ...
            order 1, layer[0]
            order 1, layer[1]
            etc.
        """
        if aq is None:
            aq = self.model.aq.find_aquifer_data(x, y)
        rv = np.zeros((self.nparam, aq.naq))
        if aq == self.aq:
            potrv = rv.reshape(
                (self.order + 1, self.nlayers, aq.naq)
            )  # clever way of using a reshaped rv here
            pot = np.zeros((self.order + 1, aq.naq))
            pot[:, :] = potbesldv(
                float(x),
                float(y),
                self.z1,
                self.z2,
                aq.lab,
                self.order,
                aq.ilap,
                aq.naq,
            )
            potrv[:] = self.aq.coef[self.layers] * pot[:, np.newaxis, :]
        return rv

    def disvecinf(self, x, y, aq=None):
        """Can be called with only one x,y value.

        Returns
        -------
        array
            (nparam, self.aq.naq) with order
            order 0, layer[0]
            order 0, layer[1]
            ...
            order 1, layer[0]
            order 1, layer[1]
            etc.
        """
        if aq is None:
            aq = self.model.aq.find_aquifer_data(x, y)
        rv = np.zeros((2, self.nparam, aq.naq))
        if aq == self.aq:
            qxqyrv = rv.reshape(
                (2, self.order + 1, self.nlayers, aq.naq)
            )  # clever way of using a reshaped rv here
            qxqy = np.zeros((2 * (self.order + 1), aq.naq))
            qxqy[:, :] = disbesldv(
                float(x),
                float(y),
                self.z1,
                self.z2,
                aq.lab,
                self.order,
                aq.ilap,
                aq.naq,
            )
            qxqyrv[0, :] = (
                self.aq.coef[self.layers] * qxqy[: self.order + 1, np.newaxis, :]
            )
            qxqyrv[1, :] = (
                self.aq.coef[self.layers] * qxqy[self.order + 1 :, np.newaxis, :]
            )
        return rv

    def plot(self, ax=None, layer=None):
        if ax is None:
            _, ax = plt.subplots()
            ax.set_aspect("equal", adjustable="datalim")
        if layer is None or np.isin(self.layers, layer).any():
            ax.plot([self.x1, self.x2], [self.y1, self.y2], "k")


@store_input
class ImpermeableWall(LineDoubletHoBase, DisvecEquation):
    """Create a segment of an impermeable wall, which is simulated with a line-doublet.

    Parameters
    ----------
    model : Model object
        Model to which the element is added
    x1 : scalar
        x-coordinate of fist point of line-doublet
    y1 : scalar
        y-coordinate of fist point of line-doublet
    x2 : scalar
        x-coordinate of second point of line-doublet
    y2 : scalar
        y-coordinate of second point of line-doublet
    order : int (default is 0)
        polynomial order of potential jump along line-doublet
        (head jump if transmissivity is equal on each side of wall)
    layers : scalar, list or array
        layer(s) in which element is placed
        if scalar: element is placed in this layer
        if list or array: element is placed in all these layers
    label: str or None
        label of element

    See Also
    --------
    :class:`.ImpermeableWallString`
    """

    def __init__(
        self,
        model,
        x1=-1,
        y1=0,
        x2=1,
        y2=0,
        order=0,
        layers=0,
        label=None,
        addtomodel=True,
    ):
        LineDoubletHoBase.__init__(
            self,
            model,
            x1,
            y1,
            x2,
            y2,
            delp=0,
            res=np.inf,
            layers=layers,
            order=order,
            name="ImpermeableWall",
            label=label,
            addtomodel=addtomodel,
        )
        self.nunknowns = self.nparam

    def initialize(self):
        LineDoubletHoBase.initialize(self)

    def setparams(self, sol):
        self.parameters[:, 0] = sol


@store_input
class LeakyWall(LineDoubletHoBase, LeakyWallEquation):
    """Create a segment of a leaky wall, which is simulated with a line-doublet.

    The specific discharge through the wall is equal to the head difference across the
    wall divided by the resistance of the wall.


    Parameters
    ----------
    model : Model object
        Model to which the element is added
    x1 : scalar
        x-coordinate of fist point of line-doublet
    y1 : scalar
        y-coordinate of fist point of line-doublet
    x2 : scalar
        x-coordinate of second point of line-doublet
    y2 : scalar
        y-coordinate of second point of line-doublet
    res : scalar
        resistance of leaky wall
    order : int (default is 0)
        polynomial order of potential jump along line-doublet
        (head jump if transmissivity is equal on each side of wall)
    layers : scalar, list or array
        layer(s) in which element is placed
        if scalar: element is placed in this layer
        if list or array: element is placed in all these layers
    label: str or None
        label of element

    See Also
    --------
    :class:`~timflow.steady.linedoublet.LeakyWallString`
    """

    def __init__(
        self,
        model,
        x1=-1,
        y1=0,
        x2=1,
        y2=0,
        res=0,
        order=0,
        layers=0,
        label=None,
        addtomodel=True,
    ):
        LineDoubletHoBase.__init__(
            self,
            model,
            x1,
            y1,
            x2,
            y2,
            delp=0,
            res=res,
            layers=layers,
            order=order,
            name="LeakyWall",
            label=label,
            addtomodel=addtomodel,
        )
        self.nunknowns = self.nparam

    def initialize(self):
        LineDoubletHoBase.initialize(self)

    def setparams(self, sol):
        self.parameters[:, 0] = sol


class LineDoubletStringBase(Element):
    def __init__(
        self,
        model,
        xy,
        closed=False,
        layers=0,
        order=0,
        res=0,
        name="LineDoubletStringBase",
        label=None,
        aq=None,
    ):
        Element.__init__(
            self, model, nparam=1, nunknowns=0, layers=0, name=name, label=label
        )
        self.xy = np.atleast_2d(xy).astype("d")
        if closed:
            self.xy = np.vstack((self.xy, self.xy[0]))
        self.order = order
        self.res = res
        self.aq = aq
        self.ldlist = []
        self.x, self.y = self.xy[:, 0], self.xy[:, 1]
        self.nld = len(self.x) - 1
        self.layers = parse_layers_for_string_element(layers, self.nld)
        self.nlayers_per_child = np.array(
            [len(self.layers[i]) for i in range(self.nld)], dtype=int
        )
        self.nlayers = int(self.nlayers_per_child.max())

    def __repr__(self):
        return self.name + " with nodes " + str(self.xy)

    def initialize(self):
        for ld in self.ldlist:
            ld.initialize()

        self.aq = []
        for ld in self.ldlist:
            if ld.aq not in self.aq:
                self.aq.append(ld.aq)
        for aq in self.aq:
            aq.add_element(self)

        self.nparam = sum(ld.nparam for ld in self.ldlist)
        self.nunknowns = self.nparam
        self.parameters = np.zeros((self.nparam, 1))

    def equation(self):
        mat = np.zeros((self.nunknowns, self.model.neq))
        rhs = np.zeros(self.nunknowns)
        ieq = 0
        for ld in self.ldlist:
            imat, irhs = ld.equation()
            mat[ieq : ieq + ld.nunknowns] = imat
            rhs[ieq : ieq + ld.nunknowns] = irhs
            ieq = ieq + ld.nunknowns
        return mat, rhs

    def potinf(self, x, y, aq=None):
        if aq is None:
            aq = self.model.aq.find_aquifer_data(x, y)
        rv = np.zeros((self.nparam, aq.naq))
        istart = 0
        for ld in self.ldlist:
            rv[istart : istart + ld.nparam] = ld.potinf(x, y, aq)
            istart += ld.nparam
        return rv

    def disvecinf(self, x, y, aq=None):
        if aq is None:
            aq = self.model.aq.find_aquifer_data(x, y)
        rv = np.zeros((2, self.nparam, aq.naq))
        istart = 0
        for ld in self.ldlist:
            rv[:, istart : istart + ld.nparam] = ld.disvecinf(x, y, aq)
            istart += ld.nparam
        return rv

    def plot(self, ax=None, layer=None):
        if ax is None:
            _, ax = plt.subplots()
            ax.set_aspect("equal", adjustable="datalim")
        for ld in self.ldlist:
            ld.plot(ax=ax, layer=layer)


@store_input
class ImpermeableWallString(LineDoubletStringBase):
    """Create a string of impermeable wall segments consisting of line-doublets.

    Parameters
    ----------
    model : Model object
        Model to which the element is added
    xy : array or list
        list or array of (x,y) pairs of coordinates of end-points of
        the segments in the string
    layers : int, list, tuple, or array
        A scalar integer, flat list, or 1D array is broadcast to every segment.
        A 2D array or nested list supplies one row per segment and may have
        unequal row lengths. A flat list is always broadcast; use nested
        single-item rows such as ``[[0], [1]]`` for one layer per segment.
    order : int (default is 0)
        polynomial order of potential jump along line-doublet
        (head jump if transmissivity is equal on each side of wall)
    label: str or None
        label of element

    See Also
    --------
    :class:`.ImpermeableWall`
    """

    def __init__(self, model, xy=None, layers=0, order=0, label=None):
        if xy is None:
            xy = [(-1, 0), (1, 0)]
        LineDoubletStringBase.__init__(
            self,
            model,
            xy,
            closed=False,
            res=np.inf,
            layers=layers,
            order=order,
            name="ImpermeableWallString",
            label=label,
            aq=None,
        )
        self.model.add_element(self)

    def initialize(self):
        self.ldlist = []
        for i in range(self.nld):
            self.ldlist.append(
                ImpermeableWall(
                    self.model,
                    x1=self.xy[i][0],
                    y1=self.xy[i][1],
                    x2=self.xy[i + 1][0],
                    y2=self.xy[i + 1][1],
                    order=self.order,
                    layers=self.layers[i],
                    addtomodel=False,
                )
            )
        super().initialize()

    def setparams(self, sol):
        self.parameters[:, 0] = sol


@store_input
class LeakyWallString(LineDoubletStringBase):
    """Create a string of leaky wall segments consisting of line-doublets.

    Parameters
    ----------
    model : Model object
        Model to which the element is added
    xy : array or list
        list or array of (x,y) pairs of coordinates of end-points of
        the segments in the string
    res : scalar
        resistance of leaky wall
    layers : int, list, tuple, or array
        A scalar integer, flat list, or 1D array is broadcast to every segment.
        A 2D array or nested list supplies one row per segment and may have
        unequal row lengths. A flat list is always broadcast; use nested
        single-item rows such as ``[[0], [1]]`` for one layer per segment.
    order : int (default is 0)
        polynomial order of potential jump along line-doublet
        (head jump if transmissivity is equal on each side of wall)
    label: str or None
        label of element

    See Also
    --------
    :class:`~timflow.steady.linedoublet.LeakyWall`
    """

    def __init__(self, model, xy=None, res=np.inf, layers=0, order=0, label=None):
        if xy is None:
            xy = [(-1, 0), (1, 0)]
        LineDoubletStringBase.__init__(
            self,
            model,
            xy,
            closed=False,
            layers=layers,
            order=order,
            res=res,
            name="LeakyWallString",
            label=label,
            aq=None,
        )
        self.model.add_element(self)

    def initialize(self):
        self.ldlist = []
        for i in range(self.nld):
            self.ldlist.append(
                LeakyWall(
                    self.model,
                    x1=self.xy[i][0],
                    y1=self.xy[i][1],
                    x2=self.xy[i + 1][0],
                    y2=self.xy[i + 1][1],
                    res=self.res,
                    order=self.order,
                    layers=self.layers[i],
                    addtomodel=False,
                )
            )
        super().initialize()

    def setparams(self, sol):
        self.parameters[:, 0] = sol


@store_input
class ImpLineDoublet(ImpermeableWall):
    """Deprecated alias for :class:`.ImpermeableWall`.

    .. deprecated::
        Use :class:`.ImpermeableWall` instead. This alias will be removed in a
        future version.
    """

    def __init__(self, *args, **kwargs):
        warnings.warn(
            "ImpLineDoublet is deprecated. Use ImpermeableWall instead.",
            DeprecationWarning,
            stacklevel=2,
        )
        super().__init__(*args, **kwargs)


@store_input
class ImpLineDoubletString(ImpermeableWallString):
    """Deprecated alias for :class:`.ImpermeableWallString`.

    .. deprecated::
        Use :class:`.ImpermeableWallString` instead. This alias will be removed
        in a future version.
    """

    def __init__(self, *args, **kwargs):
        warnings.warn(
            "ImpLineDoubletString is deprecated. Use ImpermeableWallString instead.",
            DeprecationWarning,
            stacklevel=2,
        )
        super().__init__(*args, **kwargs)


@store_input
class LeakyLineDoublet(LeakyWall):
    """Deprecated alias for :class:`~timflow.steady.linedoublet.LeakyWall`.

    .. deprecated::
        Use :class:`~timflow.steady.linedoublet.LeakyWall` instead. This alias will
        be removed in a future version.
    """

    def __init__(self, *args, **kwargs):
        warnings.warn(
            "LeakyLineDoublet is deprecated. Use LeakyWall instead.",
            DeprecationWarning,
            stacklevel=2,
        )
        super().__init__(*args, **kwargs)


@store_input
class LeakyLineDoubletString(LeakyWallString):
    """Deprecated alias for :class:`~timflow.steady.linedoublet.LeakyWallString`.

    .. deprecated::
        Use :class:`~timflow.steady.linedoublet.LeakyWallString` instead. This alias
        will be removed in a future version.
    """

    def __init__(self, *args, **kwargs):
        warnings.warn(
            "LeakyLineDoubletString is deprecated. Use LeakyWallString instead.",
            DeprecationWarning,
            stacklevel=2,
        )
        super().__init__(*args, **kwargs)
