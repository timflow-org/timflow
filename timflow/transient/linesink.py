"""Line-sink elements for transient flow.

Implements line-sinks and line-sink strings for head- or discharge-specified
features in transient simulations.

Example::

    River(ml, x1=-10, y1=0, x2=10, y2=0, tsandbc=[(0, 5)], layers=0)
"""

import warnings

import matplotlib.pyplot as plt
import numpy as np

from timflow.bessel import besselnumba
from timflow.steady.controlpoints import controlpoints, strengthinf_controlpoints
from timflow.transient.element import Element
from timflow.transient.equation import (
    HeadEquation,
    HeadEquationNew,
    MscreenDitchEquation,
    MscreenEquation,
)
from timflow.utils import parse_layers_for_string_element


class LineSinkBase(Element):
    """LineSink Base Class.

    All LineSink elements are derived from this class
    """

    def __init__(
        self,
        model,
        x1=-1,
        y1=0,
        x2=1,
        y2=0,
        tsandbc=[(0, 1)],
        res=0,
        wh="H",
        layers=0,
        type="",
        name="LineSinkBase",
        label=None,
        addtomodel=True,
    ):
        super().__init__(
            model,
            nparam=1,
            nunknowns=0,
            layers=layers,
            tsandbc=tsandbc,
            type=type,
            name=name,
            label=label,
        )
        self.nparam = len(self.layers)
        self.x1 = float(x1)
        self.y1 = float(y1)
        self.x2 = float(x2)
        self.y2 = float(y2)
        self.res = np.atleast_1d(res).astype(float)
        self.wh = wh
        if addtomodel:
            self.model.addelement(self)

    def __repr__(self):
        return (
            self.name
            + " from "
            + str((self.x1, self.y1))
            + " to "
            + str((self.x2, self.y2))
        )

    def initialize(self):
        self.xc = np.array([0.5 * (self.x1 + self.x2)])
        self.yc = np.array([0.5 * (self.y1 + self.y2)])
        self.ncp = 1
        self.z1 = self.x1 + 1j * self.y1
        self.z2 = self.x2 + 1j * self.y2
        self.L = np.abs(self.z1 - self.z2)
        self.order = 0  # This is for univform discharge only
        self.aq = self.model.aq.find_aquifer_data(self.xc, self.yc)
        self.setbc()
        coef = self.aq.coef[self.layers, :]
        self.setflowcoef()
        # self.term shape (self.nparam,self.aq.naq,self.model.npval)
        self.term = self.flowcoef * coef
        self.term2 = self.term.reshape(
            self.nparam, self.aq.naq, self.model.nint, self.model.npint
        )
        self.dischargeinf = self.flowcoef * coef
        self.dischargeinflayers = np.sum(
            self.dischargeinf * self.aq.eigvec[self.layers, :, :], 1
        )
        if isinstance(self.wh, str):
            if self.wh == "H":
                self.wh = self.aq.Haq[self.layers]
            elif self.wh == "2H":
                self.wh = 2.0 * self.aq.Haq[self.layers]
        else:
            self.wh = np.atleast_1d(self.wh) * np.ones(self.nlayers)
        # Q = (h - hls) / resfach
        self.resfach = self.res / (self.wh * self.L)
        # Q = (Phi - Phils) / resfacp
        self.resfacp = self.resfach * self.aq.T[self.layers]

    def setflowcoef(self):
        """Separate function so that this can be overloaded for other types."""
        self.flowcoef = 1.0 / self.model.p  # Step function

    def potinf(self, x, y, aq=None):
        """Can be called with only one x,y value."""
        if aq is None:
            aq = self.model.aq.find_aquifer_data(x, y)
        rv = np.zeros(
            (self.nparam, aq.naq, self.model.nint, self.model.npint), dtype=complex
        )
        if aq == self.aq:
            pot = np.zeros(self.model.npint, dtype=complex)
            for i in range(self.aq.naq):
                for j in range(self.model.nint):
                    # pot[:] = besselnumba.bessellsuniv(
                    #     x, y, self.z1, self.z2, self.aq.lab2[i, j, :], self.rzero
                    # )
                    # note that self.order=0
                    pot[:] = besselnumba.bessellsv2(
                        x,
                        y,
                        self.z1,
                        self.z2,
                        self.aq.lab2[i, j, :],
                        self.order,
                        self.rzero,
                    )
                    # Divide by L as the parameter is total discharge
                    rv[:, i, j, :] = self.term2[:, i, j, :] * pot / self.L
        return rv.reshape((self.nparam, aq.naq, self.model.npval))

    def disvecinf(self, x, y, aq=None):
        """Can be called with only one x,y value.

        Returns array of naparam, naq, npval
        """
        if aq is None:
            aq = self.model.aq.find_aquifer_data(x, y)
        rvx = np.zeros(
            (self.nparam, aq.naq, self.model.nint, self.model.npint), dtype=complex
        )
        rvy = np.zeros(
            (self.nparam, aq.naq, self.model.nint, self.model.npint), dtype=complex
        )
        if aq == self.aq:
            qxqy = np.zeros((2, self.model.npint), dtype=complex)
            for i in range(self.aq.naq):
                for j in range(self.model.nint):
                    if besselnumba.isinside(
                        self.z1, self.z2, x + y * 1j, self.rzero * self.aq.lababs[i, j]
                    ):
                        qxqy[:, :] = (
                            besselnumba.bessellsqxqyv2(
                                x,
                                y,
                                self.z1,
                                self.z2,
                                self.aq.lab2[i, j, :],
                                self.order,
                                self.rzero,
                            )
                            / self.L
                        )
                    rvx[:, i, j, :] = self.term2[:, i, j, :] * qxqy[0]
                    rvy[:, i, j, :] = self.term2[:, i, j, :] * qxqy[1]
        return (
            rvx.reshape((self.nparam, aq.naq, self.model.npval)),
            rvy.reshape((self.nparam, aq.naq, self.model.npval)),
        )

    def headinside(self, t, derivative=0):
        """The head inside the line-sink.

        Parameters
        ----------
        t : array or float
            time(s) for whih head is computed
        derivative : int
            order of the time derivative

        Returns
        -------
        array (length number of layers)
            Head inside the line-sink for each layer that
            the line-sink is screened in
        """
        return self.model.head(
            self.xc[0], self.yc[0], t, layers=self.layers, derivative=derivative
        ) - self.resfach[:, np.newaxis] * self.discharge(t, derivative=derivative)

    def plot(self, ax=None, layer=None):
        if ax is None:
            _, ax = plt.subplots()
            ax.set_aspect("equal", adjustable="datalim")
        if layer is None or np.isin(self.layers, layer).any():
            ax.plot([self.x1, self.x2], [self.y1, self.y2], "k")


class LineSink(LineSinkBase):
    """LineSink with non-zero and potentially variable discharge through time.

    Really only used for testing.
    """

    def __init__(
        self,
        model,
        x1=-1,
        y1=0,
        x2=1,
        y2=0,
        tsandQ=[(0, 1)],
        res=0,
        wh="H",
        layers=0,
        label=None,
        addtomodel=True,
    ):
        """Initialize a transient line-sink with a specified discharge."""
        super().__init__(
            model,
            x1=x1,
            y1=y1,
            x2=x2,
            y2=y2,
            tsandbc=tsandQ,
            res=res,
            wh=wh,
            layers=layers,
            type="g",
            name="LineSink",
            label=label,
            addtomodel=addtomodel,
        )


# class ZeroHeadLineSink(LineSinkBase,HeadEquation):
#'''HeadLineSink that remains zero and constant through time'''
# def __init__(self, model, x1=-1, y1=0, x2=1, y2=0, res=0.0, wh='H', \
#             layers=0, label=None, addtomodel=True):
#    LineSinkBase.__init__(self, model, x1=x1, y1=y1, x2=x2, y2=y2, \
#                          tsandbc=[(0, 0)], res=res, wh=wh, layers=layers,\
#                          type='z', name='ZeroHeadLineSink', label=label, \
#                          addtomodel=addtomodel)
#    self.nunknowns = self.nparam
#
# def initialize(self):
#    LineSinkBase.initialize(self)
#    self.parameters = np.zeros((self.model.ngvbc, self.nparam,
#                                self.model.npval), 'D')


class River(LineSinkBase, HeadEquation):
    r"""Create a head-specified line-sink with optional width and resistance.

    Inflow per unit length of line-sink is computed as:

    .. math::
        \sigma = w(h_{aq} - h_{ls})/c

    where :math:`c` is the resistance of the bottom of the line-sink,
    :math:`w` is the width over which water enters the line-sink,
    :math:`h_{aq}` is the head in the aquifer at the center of the line-sink,
    :math:`h_{ls}` is the specified head inside the line-sink
    Note that all that matters is the conductance term :math:`w/c` but
    both are specified separately

    Parameters
    ----------
    model : Model object
        Model to which the element is added
    x1 : scalar
        x-coordinate of fist point of line-sink
    y1 : scalar
        y-coordinate of fist point of line-sink
    x2 : scalar
        x-coordinate of second point of line-sink
    y2 : scalar
        y-coordinate of second point of line-sink
    tsandh : list or 2D array of (time, head) values or string
        if list or 2D array: pairs of time and head after that time
        if 'fixed': head is fixed (no change in head) during entire simulation
    res : scalar (default is 0)
        resistance of line-sink
    wh : scalar or str
        distance over which water enters line-sink
        if 'H': (default) distance is equal to the thickness of the aquifer
        layer (when flow comes mainly from one side)
        if '2H': distance is twice the thickness of the aquifer layer (when
        flow comes from both sides)
        if scalar: the width of the stream that partially penetrates the
        aquifer layer
    layers : scalar, list or array
        layer(s) in which element is placed
        if scalar: element is placed in this layer
        if list or array: element is placed in all these layers
    label: str or None
        label of element

    See Also
    --------
    :class:`~timflow.transient.linesink.RiverString`
    """

    def __init__(
        self,
        model,
        x1=-1,
        y1=0,
        x2=1,
        y2=0,
        tsandh=[(0, 1)],
        res=0,
        wh="H",
        layers=0,
        label=None,
        addtomodel=True,
    ):
        """Initialize a transient head-specified line-sink."""
        if isinstance(tsandh, str) and tsandh == "fixed":
            tsandh = [(0, 0)]
            etype = "z"
        else:
            etype = "v"
        super().__init__(
            model,
            x1=x1,
            y1=y1,
            x2=x2,
            y2=y2,
            tsandbc=tsandh,
            res=res,
            wh=wh,
            layers=layers,
            type=etype,
            name="River",
            label=label,
            addtomodel=addtomodel,
        )
        self.nunknowns = self.nparam

    def initialize(self):
        super().initialize()
        self.parameters = np.zeros(
            (self.model.ngvbc, self.nparam, self.model.npval), dtype=complex
        )
        # Needed in solving, solve for a unit head
        self.pc = self.aq.T[self.layers]


class LineSinkStringBase(Element):
    def __init__(
        self,
        model,
        xy,
        tsandbc=[(0, 1)],
        layers=0,
        type="",
        name="LineSinkStringBase",
        label=None,
    ):
        """Base class for line-sink strings."""
        super().__init__(
            model,
            nparam=1,
            nunknowns=0,
            layers=0,
            tsandbc=tsandbc,
            type=type,
            name=name,
            label=label,
        )
        self.xy = np.atleast_2d(xy).astype(float)
        self.x, self.y = self.xy[:, 0], self.xy[:, 1]
        self.nls = len(self.x) - 1
        self.layers = parse_layers_for_string_element(layers, self.nls)
        self.nlayers_per_child = np.array([len(row) for row in self.layers])
        self.nlayers = int(self.nlayers_per_child.max())
        self.lslist = []

    def __repr__(self):
        return self.name + f" with {self.nls} segments"

    def initialize(self):
        for ls in self.lslist:
            ls.initialize()
        self.ncp = self.nls
        self.nparam = sum(ls.nparam for ls in self.lslist)
        self.nunknowns = self.nparam

        self.parameters = np.zeros(
            (self.model.ngvbc, self.nparam, self.model.npval), dtype=complex
        )
        self.setbc()

    def potinf(self, x, y, aq=None):
        """Returns array (nunknowns, Nperiods)."""
        if aq is None:
            aq = self.model.aq.find_aquifer_data(x, y)
        rv = np.zeros((self.nparam, aq.naq, self.model.npval), dtype=complex)
        i = 0
        for ls in self.lslist:
            rv[i : i + ls.nparam] = ls.potinf(x, y, aq)
            i += ls.nparam
        return rv

    def disvecinf(self, x, y, aq=None):
        """Returns array (nparam, naq, npval)."""
        if aq is None:
            aq = self.model.aq.find_aquifer_data(x, y)
        rvx = np.zeros((self.nparam, aq.naq, self.model.npval), dtype=complex)
        rvy = np.zeros((self.nparam, aq.naq, self.model.npval), dtype=complex)
        i = 0
        for ls in self.lslist:
            qx, qy = ls.disvecinf(x, y, aq)
            rvx[i : i + ls.nparam] = qx
            rvy[i : i + ls.nparam] = qy
            i += ls.nparam
        return rvx, rvy

    def headinside(self, t, derivative=0):
        """The head inside the line-sink string.

        The head inside is the same for all line-sinks and layers, so it is
        computed for the first layer of the first line-sink.

        Parameters
        ----------
        t : array or float
            time(s) for whih head is computed
        derivative : int
            order of the time derivative

        Returns
        -------
        array (length ntimes)
            Head inside the line-sink string
        """
        # return single value (heads are always equal in all linesinks and layers?)
        return self.lslist[0].headinside(t, derivative=derivative)[0]

    def plot(self, ax=None, layer=None):
        if ax is None:
            _, ax = plt.subplots()
            ax.set_aspect("equal", adjustable="datalim")
        for ls in self.lslist:
            ls.plot(ax=ax, layer=layer)

    def run_after_solve(self):
        offset = 0
        for ls in self.lslist:
            ls.parameters[:] = self.parameters[:, offset : offset + ls.nparam, :]
            offset += ls.nparam

    def discharge(self, t, derivative=0):
        """Return total discharge per model layer, with shape (naq, len(t))."""
        rv = np.zeros((self.model.aq.naq, np.size(t)))
        for ls, q in zip(
            self.lslist, self.discharge_per_linesink(t, derivative), strict=True
        ):
            np.add.at(rv, ls.layers, q)
        return rv

    def discharge_list(self, t, derivative=0):
        warnings.warn(
            "discharge_list is deprecated, use discharge_per_linesink instead",
            DeprecationWarning,
            stacklevel=2,
        )
        return self.discharge_per_linesink(t, derivative=derivative)

    def discharge_per_linesink(self, t, derivative=0):
        """The discharge of each line-sink in the string.

        Parameters
        ----------
        t : array or float
            time(s) for whih discharge is computed

        Returns
        -------
        array or list of arrays
            Shape (nls, nlayers, ntimes) when segment layer counts
            match; otherwise a list of (segment nlayers, ntimes) arrays.
        """
        rv = [ls.discharge(t, derivative=derivative) for ls in self.lslist]
        return np.stack(rv) if len(set(self.nlayers_per_child)) == 1 else rv


class RiverString(LineSinkStringBase):
    r"""String of head-specified line-sinks with optional width and resistance.

    Inflow per unit length of line-sink is computed as:

    .. math::
        \sigma = w(h_{aq} - h_{ls})/c

    where :math:`c` is the resistance of the bottom of the line-sink,
    :math:`w` is the width over which water enters the line-sink,
    :math:`h_{aq}` is the head in the aquifer at the center of the line-sink,
    :math:`h_{ls}` is the specified head inside the line-sink
    Note that all that matters is the conductance term :math:`w/c` but
    both are specified separately

    Parameters
    ----------
    model : Model object
        Model to which the element is added
    xy : array or list
        list or array of (x,y) pairs of coordinates of end-points of
        line-sinks in string
    tsandh : list or 2D array of (time, head) values or string
        if list or 2D array: pairs of time and head after that time
        if 'fixed': head is fixed (no change in head) during entire simulation
    res : scalar (default is 0)
        resistance of line-sink
    wh : scalar or str
        distance over which water enters line-sink
        if 'H': (default) distance is equal to the thickness of the aquifer
        layer (when flow comes mainly from one side)
        if '2H': distance is twice the thickness of the aquifer layer (when
        flow comes from both sides)
        if scalar: the width of the stream that partially penetrates the
        aquifer layer
    layers : int, list, tuple, or array
        A scalar or flat sequence is broadcast to every segment. A 2D array or
        nested sequence supplies one row per segment, possibly of unequal length.
        Use ``[[0], [1]]`` rather than ``[0, 1]`` for one layer per segment.
        ``nlayers_per_child`` gives the counts; ``nlayers`` is their maximum.
    label: str or None
        label of element

    See Also
    --------
    :class:`~timflow.transient.linesink.River`
    """

    def __init__(
        self,
        model,
        xy=[(-1, 0), (1, 0)],
        tsandh=[(0, 1)],
        res=0,
        wh="H",
        layers=0,
        label=None,
    ):
        """Initialize a transient string of head-specified line-sinks."""
        if isinstance(tsandh, str) and tsandh == "fixed":
            tsandh = [(0, 0)]
            etype = "z"
        else:
            etype = "v"
        super().__init__(
            model,
            xy,
            tsandbc=tsandh,
            layers=layers,
            type=etype,
            name="RiverString",
            label=label,
        )
        self.tsandh = tsandh
        self.res = np.atleast_1d(res).astype(float)
        self.wh = wh
        self.model.addelement(self)

    def initialize(self):
        self.lslist = []
        for i in range(self.nls):
            self.lslist.append(
                River(
                    self.model,
                    x1=self.x[i],
                    y1=self.y[i],
                    x2=self.x[i + 1],
                    y2=self.y[i + 1],
                    tsandh=self.tsandh,
                    res=self.res,
                    wh=self.wh,
                    layers=self.layers[i],
                    label=None,
                    addtomodel=False,
                )
            )
        super().initialize()

    def equation(self):
        mat = np.empty((self.nunknowns, self.model.neq, self.model.npval), dtype=complex)
        rhs = np.empty(
            (self.nunknowns, self.model.ngvbc, self.model.npval), dtype=complex
        )
        iself = self.model.elementlist.index(self)
        jself = sum(e.nunknowns for e in self.model.elementlist[:iself])
        if self.type == "v":
            ivbc = self.model.ngbc + self.model.vbclist.index(self)
        ieq = 0
        for ls in self.lslist:
            end = ieq + ls.nunknowns
            matls, rhsls = ls.equation()
            mat[ieq:end] = matls
            rhs[ieq:end] = rhsls
            for icp in range(ls.ncp):
                istart = icp * ls.nlayers
                for i in range(ls.nlayers):
                    local = istart + i
                    row = ieq + local
                    mat[row, jself + row] -= (
                        ls.resfacp[local] * ls.dischargeinflayers[local]
                    )
                    if self.type == "v":
                        rhs[row, ivbc] = ls.pc[local] / self.model.p
            ieq = end
        return mat, rhs


class MscreenLineSink(LineSinkBase, MscreenEquation):
    """MscreenLineSink that varies through time.

    Must be screened in multiple layers but heads are same in all screened layers
    """

    def __init__(
        self,
        model,
        x1=-1,
        y1=0,
        x2=1,
        y2=0,
        tsandQ=[(0.0, 1.0)],
        res=0.0,
        wh="H",
        layers=[0, 1],
        vres=0.0,
        wv=1.0,
        label=None,
        addtomodel=True,
    ):
        """Initialize a transient multi-screen line-sink."""
        # assert len(layers) > 1, "number of layers must be at least 2"
        super().__init__(
            model,
            x1=x1,
            y1=y1,
            x2=x2,
            y2=y2,
            tsandbc=tsandQ,
            res=res,
            wh=wh,
            layers=layers,
            type="v",
            name="MscreenLineSink",
            label=label,
            addtomodel=addtomodel,
        )
        self.nunknowns = self.nparam
        # Vertical resistance inside line-sink
        self.vres = np.atleast_1d(vres)
        self.wv = wv
        if len(self.vres) == 1:
            self.vres = self.vres[0] * np.ones(self.nlayers - 1)

    def initialize(self):
        super().initialize()
        self.parameters = np.zeros(
            (self.model.ngvbc, self.nparam, self.model.npval), dtype=complex
        )
        # Qv = (hn - hn-1) / vresfac[n - 1]
        self.vresfac = self.vres / (self.wv * self.L)


class DitchString(LineSinkStringBase):
    r"""Create ditch consisting of a string of line-sinks.

    The total discharge for the string is specified and divided over the line-sinks such
    that the head at the center inside each line-sink is equal. A width and resistance
    may optionally be specified.

    Inflow per unit length of line-sink is computed as:

    .. math::
        \sigma = w(h_{aq} - h_{ls})/c

    where :math:`c` is the resistance of the bottom of the line-sink,
    :math:`w` is the width over which water enters the line-sink,
    :math:`h_{aq}` is the head in the aquifer at the center of the line-sink,
    :math:`h_{ls}` is the specified head inside the line-sink
    Note that all that matters is the conductance term :math:`w/c` but
    both are specified separately

    Parameters
    ----------
    model : Model object
        Model to which the element is added
    xy : array or list
        list or array of (x,y) pairs of coordinates of end-points of
        line-sinks in string
    tsandQ : list or 2D array of (time, discharge) values
        if list or 2D array: pairs of time and discharge after that time
    res : scalar (default is 0)
        resistance of line-sink
    wh : scalar or str
        distance over which water enters line-sink
        if 'H': (default) distance is equal to the thickness of the aquifer
        layer (when flow comes mainly from one side)
        if '2H': distance is twice the thickness of the aquifer layer (when
        flow comes from both sides)
        if scalar: the width of the stream that partially penetrates the
        aquifer layer
    layers : int, list, tuple, or array
        A scalar or flat sequence is broadcast to every segment. A 2D array or
        nested sequence supplies one row per segment, possibly of unequal length.
        Use ``[[0], [1]]`` rather than ``[0, 1]`` for one layer per segment.
    Astorage : float or None
        Optional surface storage area of the ditch.
    label: str or None
        label of element
    """

    def __init__(
        self,
        model,
        xy=[(-1, 0), (1, 0)],
        tsandQ=[(0, 1)],
        res=0,
        wh="H",
        layers=0,
        Astorage=None,
        label=None,
    ):
        """Initialize a transient ditch string with specified discharge."""
        super().__init__(
            model,
            xy=xy,
            tsandbc=tsandQ,
            layers=layers,
            type="v",
            name="DitchString",
            label=label,
        )
        self.res = res
        self.wh = wh
        self.Astorage = Astorage
        self.model.addelement(self)

    def initialize(self):
        self.lslist = []
        for i in range(self.nls):
            self.lslist.append(
                MscreenLineSink(
                    self.model,
                    x1=self.x[i],
                    y1=self.y[i],
                    x2=self.x[i + 1],
                    y2=self.y[i + 1],
                    tsandQ=self.tsandbc,
                    res=self.res,
                    wh=self.wh,
                    layers=self.layers[i],
                    label=None,
                    addtomodel=False,
                )
            )
        super().initialize()

    def equation(self):
        """Build equal-head equations and a total-discharge balance for the ditch."""
        mat = np.empty((self.nunknowns, self.model.neq, self.model.npval), dtype=complex)
        rhs = np.empty(
            (self.nunknowns, self.model.ngvbc, self.model.npval), dtype=complex
        )
        iself = self.model.elementlist.index(self)
        jself = sum(e.nunknowns for e in self.model.elementlist[:iself])
        ivbc = self.model.ngbc + self.model.vbclist.index(self)
        ieq = 0
        head_rows = []
        for ls in self.lslist:
            end = ieq + ls.nunknowns
            matls, rhsls = ls.equation()
            mat[ieq:end] = matls
            rhs[ieq:end] = rhsls
            for icp in range(ls.ncp):
                local = icp * ls.nlayers
                first = ieq + local
                last = first + ls.nlayers - 1
                for i in range(ls.nlayers - 1):
                    mat[first + i, jself + first + i] -= (
                        ls.resfach[local + i] * ls.dischargeinflayers[local + i]
                    )
                    mat[first + i, jself + first + i + 1] += (
                        ls.resfach[local + i + 1] * ls.dischargeinflayers[local + i + 1]
                    )

                mat[last] = 0
                rhs[last] = 0
                col = 0
                for e in self.model.elementlist:
                    if e.nunknowns:
                        mat[last, col : col + e.nunknowns] = (
                            e.potinflayers(ls.xc[icp], ls.yc[icp], ls.layers)[0]
                            / ls.aq.T[ls.layers[0]]
                        )
                        col += e.nunknowns
                mat[last, jself + first] -= (
                    ls.resfach[local] * ls.dischargeinflayers[local]
                )
                for i, e in enumerate(self.model.gbclist):
                    rhs[last, i] = (
                        -e.unitpotentiallayers(ls.xc[icp], ls.yc[icp], ls.layers)[0]
                        / ls.aq.T[ls.layers[0]]
                    )
                head_rows.append(last)
            ieq = end

        first_mat = mat[head_rows[0]].copy()
        first_rhs = rhs[head_rows[0]].copy()
        for current, following in zip(head_rows[:-1], head_rows[1:], strict=True):
            mat[current] -= mat[following]
            rhs[current] -= rhs[following]

        mat[-1] = 0
        mat[-1, jself : jself + self.nparam] = 1
        rhs[-1] = 0
        if self.Astorage is not None:
            factor = self.Astorage * self.model.p**2
            mat[-1] -= factor * first_mat
            # Keep each given boundary's storage contribution in its own RHS column.
            rhs[-1] -= factor * first_rhs
        rhs[-1, ivbc] += 1
        return mat, rhs


class LineSinkHoBase(Element):
    """Higher Order LineSink Base Class.

    All Higher Order Line Sink elements are derived from this class
    """

    def __init__(
        self,
        model,
        x1=-1,
        y1=0,
        x2=1,
        y2=0,
        tsandbc=[(0.0, 1.0)],
        res=0.0,
        wh="H",
        order=0,
        layers=0,
        type="",
        name="LineSinkBase",
        label=None,
        addtomodel=True,
    ):
        super().__init__(
            model,
            nparam=1,
            nunknowns=0,
            layers=layers,
            tsandbc=tsandbc,
            type=type,
            name=name,
            label=label,
        )
        self.order = order
        self.nparam = (self.order + 1) * len(self.layers)
        self.x1 = float(x1)
        self.y1 = float(y1)
        self.x2 = float(x2)
        self.y2 = float(y2)
        self.res = res
        self.wh = wh
        if addtomodel:
            self.model.addelement(self)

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
        self.xc, self.yc = controlpoints(self.ncp, self.z1, self.z2, eps=1e-6)
        #
        self.aq = self.model.aq.find_aquifer_data(self.xc[0], self.yc[0])
        self.setbc()
        coef = self.aq.coef[self.layers, :]
        self.setflowcoef()
        self.term = self.flowcoef * coef
        self.term2 = self.term.reshape(
            self.nlayers, self.aq.naq, self.model.nint, self.model.npint
        )
        self.dischargeinf = self.flowcoef * coef
        fac = np.zeros(self.order + 1)
        for n in range(self.order + 1):
            fac[n] = (1 ** (n + 1) - (-1) ** (n + 1)) / (n + 1) / 2
        self.dischargeinf = self.dischargeinf * fac[:, np.newaxis, np.newaxis]
        self.dischargeinflayers = np.sum(
            self.dischargeinf * self.aq.eigvec[self.layers, :, :], 1
        )
        # tested for 1 layer
        fac = self.flowcoef * coef
        self.strengthinflayers = np.sum(fac * self.aq.eigvec[self.layers, :, :], 1)
        strengthinf = strengthinf_controlpoints(self.ncp, self.nlayers)
        self.strengthinflayers = strengthinf[:, :, None] * self.strengthinflayers
        if self.wh == "H":
            self.wh = self.aq.Haq[self.layers]
        elif self.wh == "2H":
            self.wh = 2.0 * self.aq.Haq[self.layers]
        else:
            self.wh = np.atleast_1d(self.wh) * np.ones(self.nlayers)
        # Q = (h - hls) / resfach
        self.resfach = self.res / (self.wh * self.L)
        # Q = (Phi - Phils) / resfacp
        self.resfacp = self.resfach * self.aq.T[self.layers]

    def setflowcoef(self):
        """Separate function so that this can be overloaded for other types."""
        self.flowcoef = 1 / self.model.p  # Step function

    def potinf(self, x, y, aq=None):
        """Can be called with only one x,y value."""
        if aq is None:
            aq = self.model.aq.find_aquifer_data(x, y)
        rv = np.zeros(
            (self.nparam, aq.naq, self.model.nint, self.model.npint), dtype=complex
        )
        if aq == self.aq:
            pot = np.zeros((self.order + 1, self.model.npint), dtype=complex)
            for i in range(self.aq.naq):
                for j in range(self.model.nint):
                    if besselnumba.isinside(
                        self.z1, self.z2, x + y * 1j, self.rzero * self.aq.lababs[i, j]
                    ):
                        pot[:, :] = (
                            besselnumba.bessellsv2(
                                x,
                                y,
                                self.z1,
                                self.z2,
                                self.aq.lab2[i, j, :],
                                self.order,
                                self.rzero,
                            )
                            / self.L
                        )
                    for k in range(self.nlayers):
                        rv[k :: self.nlayers, i, j, :] = self.term2[k, i, j, :] * pot
        return rv.reshape((self.nparam, aq.naq, self.model.npval))

    def disvecinf(self, x, y, aq=None):
        """Can be called with only one x,y value."""
        if aq is None:
            aq = self.model.aq.find_aquifer_data(x, y)
        rvx = np.zeros(
            (self.nparam, aq.naq, self.model.nint, self.model.npint), dtype=complex
        )
        rvy = np.zeros(
            (self.nparam, aq.naq, self.model.nint, self.model.npint), dtype=complex
        )
        if aq == self.aq:
            qxqy = np.zeros((2 * (self.order + 1), self.model.npint), dtype=complex)
            for i in range(self.aq.naq):
                for j in range(self.model.nint):
                    if besselnumba.isinside(
                        self.z1, self.z2, x + y * 1j, self.rzero * self.aq.lababs[i, j]
                    ):
                        qxqy[:, :] = (
                            besselnumba.bessellsqxqyv2(
                                x,
                                y,
                                self.z1,
                                self.z2,
                                self.aq.lab2[i, j, :],
                                self.order,
                                self.rzero,
                            )
                            / self.L
                        )
                    for k in range(self.nlayers):
                        rvx[k :: self.nlayers, i, j, :] = (
                            self.term2[k, i, j, :] * qxqy[: self.order + 1, :]
                        )
                        rvy[k :: self.nlayers, i, j, :] = (
                            self.term2[k, i, j, :] * qxqy[self.order + 1 :, :]
                        )
        return (
            rvx.reshape((self.nparam, aq.naq, self.model.npval)),
            rvy.reshape((self.nparam, aq.naq, self.model.npval)),
        )

    def headinside(self, t):
        """The head inside the line-sink.

        Returns
        -------
        array (length number of screens)
            Head inside the well for each screen
        """
        return self.model.head(self.xc, self.yc, t)[self.layers] - self.resfach[
            :, np.newaxis
        ] * self.discharge(t)

    def plot(self, ax=None, layer=None):
        if ax is None:
            _, ax = plt.subplots()
            ax.set_aspect("equal", adjustable="datalim")
        if layer is None or np.isin(self.layers, layer).any():
            ax.plot([self.x1, self.x2], [self.y1, self.y2], "k")


class LineSinkHo(LineSinkHoBase):
    """LineSinkHo with non-zero and potentially variable discharge through time.

    Really only used for testing.
    """

    def __init__(
        self,
        model,
        x1=-1,
        y1=0,
        x2=1,
        y2=0,
        tsandbc=[(0.0, 1.0)],
        res=0.0,
        wh="H",
        order=0,
        layers=0,
        label=None,
        addtomodel=True,
    ):
        """Initialize a transient higher-order discharge line-sink."""
        super().__init__(
            model,
            x1=x1,
            y1=y1,
            x2=x2,
            y2=y2,
            tsandbc=tsandbc,
            res=res,
            wh=wh,
            order=order,
            layers=layers,
            type="g",
            name="LineSinkHo",
            label=label,
            addtomodel=addtomodel,
        )


class RiverHo(LineSinkHoBase, HeadEquationNew):
    # class RiverHo(LineSinkHoBase, HeadEquationNores):
    """River of which the head varies through time.

    May be screened in multiple layers but all with the same head
    """

    def __init__(
        self,
        model,
        x1=-1,
        y1=0,
        x2=1,
        y2=0,
        tsandh=[(0.0, 1.0)],
        res=0.0,
        wh="H",
        order=0,
        layers=0,
        label=None,
        addtomodel=True,
    ):
        """Initialize a transient higher-order head-specified line-sink."""
        if isinstance(tsandh, str) and tsandh == "fixed":
            tsandh = [(0, 0)]
            etype = "z"
        else:
            etype = "v"
        super().__init__(
            model,
            x1=x1,
            y1=y1,
            x2=x2,
            y2=y2,
            tsandbc=tsandh,
            res=res,
            wh=wh,
            order=order,
            layers=layers,
            type=etype,
            name="RiverHo",
            label=label,
            addtomodel=addtomodel,
        )
        self.nunknowns = self.nparam

    def initialize(self):
        super().initialize()
        self.parameters = np.zeros(
            (self.model.ngvbc, self.nparam, self.model.npval), dtype=complex
        )
        self.pc = np.empty(self.nparam)
        for i, T in enumerate(self.aq.T[self.layers]):
            # Needed in solving; solve for a unit head
            self.pc[i :: self.nlayers] = T


class HeadLineSink(River):
    """Deprecated alias for :class:`~timflow.transient.linesink.River`.

    .. deprecated::
        Use :class:`~timflow.transient.linesink.River` instead. This alias will be
        removed in a future version.
    """

    def __init__(self, *args, **kwargs):
        warnings.warn(
            "HeadLineSink is deprecated. Use River instead.",
            DeprecationWarning,
            stacklevel=2,
        )
        super().__init__(*args, **kwargs)


class HeadLineSinkString(RiverString):
    """Deprecated alias for :class:`~timflow.transient.linesink.RiverString`.

    .. deprecated::
        Use :class:`~timflow.transient.linesink.RiverString` instead. This alias
        will be removed in a future version.
    """

    def __init__(self, *args, **kwargs):
        warnings.warn(
            "HeadLineSinkString is deprecated. Use RiverString instead.",
            DeprecationWarning,
            stacklevel=2,
        )
        super().__init__(*args, **kwargs)


class HeadLineSinkHo(RiverHo):
    """Deprecated alias for :class:`.RiverHo`.

    .. deprecated::
        Use :class:`.RiverHo` instead. This alias will be removed in a
        future version.
    """

    def __init__(self, *args, **kwargs):
        warnings.warn(
            "HeadLineSinkHo is deprecated. Use RiverHo instead.",
            DeprecationWarning,
            stacklevel=2,
        )
        super().__init__(*args, **kwargs)


class LineSinkDitchString(DitchString):
    """Deprecated alias for :class:`~timflow.transient.linesink.DitchString`.

    .. deprecated::
        Use :class:`~timflow.transient.linesink.DitchString` instead. This alias
        will be removed in a future version.
    """

    def __init__(self, *args, **kwargs):
        warnings.warn(
            "LineSinkDitchString is deprecated. Use DitchString instead.",
            DeprecationWarning,
            stacklevel=2,
        )
        super().__init__(*args, **kwargs)
