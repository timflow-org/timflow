"""Models for transient flow.

Defines `ModelMaq` and `Model3D` to construct transient aquifer systems
and solve for heads and flows over time.

Example::

    ml = ModelMaq(kaq=[10, 20], z=[20, 12, 10, 0], c=[1000], Saq=[1e-4, 1e-4])
    # ... add elements
    ml.solve()
"""

import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
from itertools import repeat
from warnings import warn

import numpy as np
import pandas as pd
from tqdm import tqdm

from timflow.transient.aquifer import Aquifer, SimpleAquifer
from timflow.transient.aquifer_parameters import param_3d, param_maq
from timflow.transient.invlapnumba import (
    compute_laplace_parameters_numba,
    invlap,
    invlapcomp,
)
from timflow.transient.plots import PlotTransient, PlotTransientXsection

_WORKER_STATE = {"model": None}


def _init_worker(model):
    """Initialize a single model instance per worker process."""
    _WORKER_STATE["model"] = model


def _compute_head_mp(xi, yi, t, layers):
    """Helper function for parallel computation of head_array."""
    return _WORKER_STATE["model"].head(xi, yi, t, layers)


def _compute_velocity_mp(xi, yi, zi, t):
    """Helper function for parallel computation of velocity_array."""
    try:
        vv = _WORKER_STATE["model"].velocomp(xi, yi, zi, t)
    except (ZeroDivisionError, ValueError):
        vv = np.full((3,), np.nan)
    return vv


def _compute_disvec_mp(xi, yi, t, layers):
    """Helper function for parallel computation of disvec_array."""
    return _WORKER_STATE["model"].disvec(xi, yi, t, layers)


class Model:
    def __init__(
        self,
        kaq=[1, 1],
        z=[3, 2, 1],
        Haq=[1, 1],
        Hll=[0],
        c=[1e100, 100],
        Saq=[1e-4, 1e-4],
        Sll=[0],
        leffaq=0,
        leffll=0,
        poraq=0.3,
        porll=0.3,
        ltype=["a", "a"],
        topboundary="conf",
        phreatictop=False,
        tmin=1,
        tmax=10,
        tstart=0,
        M=10,
        kzoverkh=None,
        model3d=False,
        steady=None,
    ):
        self.elementlist = []
        self.elementdict = {}
        self.vbclist = []  # variable boundary condition 'v' elements
        self.zbclist = []  # zero and constant boundary condition 'z' elements
        self.gbclist = []  # given boundary condition 'g' elements
        # note: given bc elements don't have any unknowns
        self.tmin = tmin
        self.tmax = tmax
        self.tstart = tstart
        self.M = M
        self.aq = Aquifer(
            self,
            kaq,
            z,
            Haq,
            Hll,
            c,
            Saq,
            Sll,
            leffaq,
            leffll,
            poraq,
            porll,
            ltype,
            topboundary,
            phreatictop,
            kzoverkh,
            model3d,
        )
        self.compute_laplace_parameters()
        self.name = "Model"
        self.model_type = "transient"  # Model type for plotting and other purposes
        self.steady = steady
        if self.steady is not None:
            self.steady.solve()

        self.plots = PlotTransient(self)
        self.plot = self.plots.topview

        # NOTE: reinstate later, after deprecation below is removed?
        # self.xsection = self.plots.xsection

        self.initialized = False

    def xsection(self, *args, **kwargs):
        raise DeprecationWarning(
            "This method is deprecated. Use `ml.plots.head_along_line()` instead."
        )

    def contour(self, *args, **kwargs):
        warn(
            category=DeprecationWarning,
            message="This method is deprecated. Use `ml.plots.contour()` instead.",
            stacklevel=1,
        )
        self.plots.contour(*args, **kwargs)

    def __repr__(self):
        return (
            f"{self.name}: {self.aq.naq} aquifer(s), tmin={self.tmin}, tmax={self.tmax}"
        )

    def initialize(self):
        # remove inhom elements (they are added again by inhom initialize)
        self.gbclist = [e for e in self.gbclist if not e.inhomelement]
        self.vbclist = [e for e in self.vbclist if not e.inhomelement]
        self.zbclist = [e for e in self.zbclist if not e.inhomelement]
        self.aq.initialize()
        self.gvbclist = self.gbclist + self.vbclist
        self.vzbclist = self.vbclist + self.zbclist
        # Given elements are first in list
        self.elementlist = self.gbclist + self.vbclist + self.zbclist
        self.ngbc = len(self.gbclist)
        self.nvbc = len(self.vbclist)
        self.nzbc = len(self.zbclist)
        self.ngvbc = self.ngbc + self.nvbc
        for e in self.elementlist:
            e.initialize()
        # lists used for inverse transform
        enumber = []
        etstart = []
        ebc = []
        for k in range(self.ngvbc):
            e = self.gvbclist[k]
            enumber.extend(len(e.tstart) * [k])
            etstart.extend(list(e.tstart))
            ebc.extend(list(e.bc))
        self.enumber = np.array(enumber)
        self.etstart = np.array(etstart)
        self.ebc = np.array(ebc)
        self.initialized = True

    def addelement(self, e):
        self.add_element(e)

    def add_element(self, e):
        if e.label is not None:
            self.elementdict[e.label] = e
        if e.type == "g":
            self.gbclist.append(e)
        elif e.type == "v":
            self.vbclist.append(e)
        elif e.type == "z":
            self.zbclist.append(e)
        self.initialized = False

    def removeelement(self, e):
        self.remove_element(e)

    def remove_element(self, e):
        if e.label is not None:
            self.elementdict.pop(e.label)
        if e.type == "g":
            self.gbclist.remove(e)
        elif e.type == "v":
            self.vbclist.remove(e)
        elif e.type == "z":
            self.zbclist.remove(e)
        self.initialized = False

    def compute_laplace_parameters(self):
        """Compute the parameters for the Laplace transform inversion.

        Attributes
        ----------
        nint: Number of time intervals
        npint: Number of p values per interval
        npval: Total number of p values (nint * npint)
        p[npval]: Array with p values
        """
        itmin = np.floor(np.log10(self.tmin))
        itmax = np.ceil(np.log10(self.tmax))
        self.tintervals = 10.0 ** np.arange(itmin, itmax + 1)
        # lower and upper limit are adjusted to prevent any problems from t
        # exactly at the beginning and end of the interval
        # also, you cannot count on t >= 10 ** log10(t) for all possible t
        self.tintervals[0] = self.tintervals[0] * (1 - 1e-8)
        self.tintervals[-1] = self.tintervals[-1] * (1 + 1e-8)
        self.nint = len(self.tintervals) - 1  # number of p-intervals
        self.npint = 2 * self.M + 1  # number of p values in an interval
        self.npval = self.nint * self.npint
        # numba
        self.p = np.zeros((self.nint, self.npint), dtype=np.complex128)
        for i in range(self.nint):
            self.p[i] = compute_laplace_parameters_numba(self.tintervals[i + 1], self.M)
        # TODO: make self.p a 2D array
        self.p = np.ravel(self.p)
        # self.aq.initialize()

    def potential(self, x, y, t, layers=None, aq=None, derivative=0, returnphi=0):
        """Returns pot[naq, ntimes] if layers=None, otherwise pot[len(layers), ntimes].

        t must be ordered.
        """
        if aq is None:
            aq = self.aq.find_aquifer_data(x, y)
        if layers is None:
            layers = range(aq.naq)
        else:
            layers = np.atleast_1d(layers)
        nlayers = len(layers)
        time = np.atleast_1d(t) - self.tstart  # used to be ).copy()
        pot = np.zeros((self.ngvbc, aq.naq, self.npval), dtype=complex)
        for i in range(self.ngbc):
            pot[i, :] += self.gbclist[i].unitpotential(x, y, aq)
        for e in self.vzbclist:
            pot += e.potential(x, y, aq)
        if layers is None:
            pot = np.sum(pot[:, np.newaxis, :, :] * aq.eigvec, 2)
        else:
            pot = np.sum(pot[:, np.newaxis, :, :] * aq.eigvec[layers, :], 2)
        if derivative > 0:
            pot *= self.p**derivative
        if returnphi:
            return pot
        rv = invlapcomp(
            time,
            pot,
            self.npint,
            self.M,
            self.tintervals,
            self.enumber,
            self.etstart,
            self.ebc,
            nlayers,
        )
        return rv

    def potentialone(self, x, y, time, layers=None, aq=None, derivative=0, returnphi=0):
        """Returns pot[naq] if layers=None, otherwise pot[len(layers)].

        time is one value.
        """
        if aq is None:
            aq = self.aq.find_aquifer_data(x, y)
        if layers is None:
            layers = range(aq.naq)
        else:
            layers = np.atleast_1d(layers)
        nlayers = len(layers)
        time = np.atleast_1d(time) - self.tstart  # used to be ).copy()
        jtime = np.searchsorted(self.tintervals, time)[0] - 1
        assert 0 <= jtime <= len(self.tintervals), "time not in tintervals"
        pot = np.zeros((self.ngvbc, aq.naq, self.npint), dtype=complex)
        for i in range(self.ngbc):
            pot[i, :] += self.gbclist[i].unitpotentialone(x, y, jtime, aq)
        for e in self.vzbclist:
            pot += e.potential(x, y, aq)
        if layers is None:
            pot = np.sum(pot[:, np.newaxis, :, :] * aq.eigvec2[:, :, jtime], 2)
        else:
            pot = np.sum(pot[:, np.newaxis, :, :] * aq.eigvec2[layers, :, jtime], 2)
        if derivative > 0:
            pot *= self.p**derivative
        if returnphi:
            return pot
        rv = invlapcomp(
            time,
            pot[:, :, :],
            self.npint,
            self.M,
            self.tintervals[jtime : jtime + 2],
            self.enumber,
            self.etstart,
            self.ebc,
            nlayers,
        )
        return rv

    def disvec(self, x, y, t, layers=None, aq=None, derivative=0):
        """Compute discharge vectgor.

        Returns qx[naq, ntimes], qy[naq, ntimes] if layers=None, otherwise
        qx[len(layers,Ntimes)],qy[len(layers, ntimes)].

        t must be ordered.
        """
        if aq is None:
            aq = self.aq.find_aquifer_data(x, y)
        if layers is None:
            layers = range(aq.naq)
        else:
            layers = np.atleast_1d(layers)
        nlayers = len(layers)
        time = np.atleast_1d(t) - self.tstart
        disx = np.zeros((self.ngvbc, aq.naq, self.npval), dtype=complex)
        disy = np.zeros((self.ngvbc, aq.naq, self.npval), dtype=complex)
        for i in range(self.ngbc):
            qx, qy = self.gbclist[i].unitdisvec(x, y, aq)
            disx[i, :] += qx
            disy[i, :] += qy
        for e in self.vzbclist:
            qx, qy = e.disvec(x, y, aq)
            disx += qx
            disy += qy
        if layers is None:
            disx = np.sum(disx[:, np.newaxis, :, :] * aq.eigvec, 2)
            disy = np.sum(disy[:, np.newaxis, :, :] * aq.eigvec, 2)
        else:
            disx = np.sum(disx[:, np.newaxis, :, :] * aq.eigvec[layers, :], 2)
            disy = np.sum(disy[:, np.newaxis, :, :] * aq.eigvec[layers, :], 2)
        if derivative > 0:
            disx *= self.p**derivative
            disy *= self.p**derivative
        rvx = invlapcomp(
            time,
            disx,
            self.npint,
            self.M,
            self.tintervals,
            self.enumber,
            self.etstart,
            self.ebc,
            nlayers,
        )
        rvy = invlapcomp(
            time,
            disy,
            self.npint,
            self.M,
            self.tintervals,
            self.enumber,
            self.etstart,
            self.ebc,
            nlayers,
        )
        return rvx, rvy

    def head(self, x, y, t, layers=None, aq=None, derivative=0, neglect_steady=False):
        """Head at x, y, t where t can be multiple times.

        Parameters
        ----------
        x : float
        y : float
        t : list or array
            times for which grid is returned
        layers : integer, list or array, optional
            layers for which grid is returned
            if None: all layers are returned

        Returns
        -------
        h : array size `nlayers, ntimes`
        """
        if aq is None:
            aq = self.aq.find_aquifer_data(x, y)
        if layers is None:
            layers = range(aq.naq)
        else:
            layers = np.atleast_1d(layers)  # corrected for base zero
        pot = self.potential(x, y, t, layers, aq, derivative)
        h = aq.potential_to_head(pot, layers)
        if self.steady is not None:
            if not neglect_steady:
                htimml = self.steady.head(x, y, layers=layers)
                h += htimml[:, np.newaxis]
        return h

    def headinvertical(self, x, y, z, t, aq=None, returneta=False):
        """Head along vertical line at x, y, z, t.

        Parameters
        ----------
        x : float
        y : float
        z : float, list, or array
        t : float, list, or array

        Returns
        -------
        h : array size `ntimes, nz`
        """
        z = np.atleast_1d(z)
        t = np.atleast_1d(t)
        rv = np.zeros((len(z), len(t)))
        if aq is None:
            aq = self.aq.find_aquifer_data(x, y)
        headbar = (
            self.potential(x, y, t, aq=aq, returnphi=True)
            / aq.T[np.newaxis, :, np.newaxis]
        )
        haq = invlapcomp(
            t,
            headbar,
            self.npint,
            self.M,
            self.tintervals,
            self.enumber,
            self.etstart,
            self.ebc,
            aq.naq,
        )
        for iz in range(len(z)):
            lay, ltype, _ = aq.findlayer(z[iz])
            if ltype == "a":
                rv[iz] = haq[lay]
            elif ltype == "l":
                if aq.topboundary == "sem":
                    if hasattr(aq, "tsandhstar") and aq.tsandhstar is not None:
                        h0 = 1 / self.p  # hard coded as 1 / p
                    else:
                        h0 = 0
                    if lay == 0:
                        htop = h0
                        ztop = aq.z[0]
                    else:
                        htop = headbar[:, lay - 1]
                        ztop = aq.zaqbot[lay - 1]
                    eta = aq.leffll[lay] * h0 + (
                        (htop - aq.leffll[lay] * h0)
                        * np.sinh(aq.alpha[lay] * (z[iz] - aq.zaqtop[lay]))
                        + (headbar[:, lay] - aq.leffll[lay] * h0)
                        * np.sinh(aq.alpha[lay] * (ztop - z[iz]))
                    ) / np.sinh(aq.alpha[lay] * aq.Hll[lay])
                else:  # aq.topboundary == "lea"
                    if lay == 0:
                        eta = (
                            headbar[:, lay]
                            * np.cosh(aq.alpha[lay] * (aq.z[lay] - z[iz]))
                            / np.cosh(aq.alpha[lay] * aq.Hll[lay])
                        )
                    else:
                        ztop = aq.zaqbot[lay - 1]
                        eta = (
                            headbar[:, lay - 1]
                            * np.sinh(aq.alpha[lay] * (z[iz] - aq.zaqtop[lay]))
                            + headbar[:, lay] * np.sinh(aq.alpha[lay] * (ztop - z[iz]))
                        ) / np.sinh(aq.alpha[lay] * aq.Hll[lay])

                eta = eta[:, np.newaxis, :]
                if returneta:
                    return eta
                rv[iz] = invlapcomp(
                    t,
                    eta,
                    self.npint,
                    self.M,
                    self.tintervals,
                    self.enumber,
                    self.etstart,
                    self.ebc,
                    1,
                )
        #        if aq.topboundary[:3] == "sem":
        #            rv += aq.headsemitoplayer(x, y, z, t)
        return rv

    def velocompold(self, x, y, z, t, aq=None, layer_ltype=[0, 0]):
        # implemented for one layer
        if aq is None:
            aq = self.aq.find_aquifer_data(x, y)
        assert (z <= aq.z[0]) & (z >= aq.z[-1]), "z value not inside aquifer"
        if layer_ltype is None:
            layer, ltype, dummy = aq.findlayer(z)
        else:
            layer, ltype = layer_ltype
        qx, qy = self.disvec(x, y, t, aq=aq)
        layer = layer_ltype[0]
        vx = qx[layer] / (aq.Haq[layer] * aq.poraq[layer])
        vy = qy[layer] / (aq.Haq[layer] * aq.poraq[layer])
        vz = np.zeros_like(vx)
        return vx, vy, vz

    def velocomp(self, x, y, z, t, aq=None, layer_ltype=None):
        # compute velocity for one point x, y, z, t
        if aq is None:
            aq = self.aq.find_aquifer_data(x, y)
        assert (z <= aq.z[0]) & (z >= aq.z[-1]), "z value not inside aquifer"
        if layer_ltype is None:
            layer, ltype, dummy = aq.findlayer(z)
        else:
            layer, ltype = layer_ltype
        if ltype == "l":  # inside leaky layer
            vx = 0.0
            vy = 0.0
            if layer == 0:
                h = self.head(x, y, t, layers=layer, aq=aq, neglect_steady=True)
                qz = (h[0, 0] - 0.0) / aq.c[0]
            else:
                h = self.head(
                    x, y, t, layers=[layer - 1, layer], aq=aq, neglect_steady=True
                )
                qz = (h[1, 0] - h[0, 0]) / aq.c[
                    layer
                ]  # TODO: include storage in leaky layer
            vz = qz / aq.porll[layer]
        else:  # in aquifer layer
            h = self.head(x, y, t, layers=layer, aq=aq, neglect_steady=True)
            qx, qy = self.disvec(x, y, t, aq=aq)
            vx = qx[layer, 0] / (
                aq.Haq[layer] * (aq.poraq[layer] + aq.Saq[layer] * h[0, 0])
            )
            vy = qy[layer, 0] / (
                aq.Haq[layer] * (aq.poraq[layer] + aq.Saq[layer] * h[0, 0])
            )
            #
            h = np.zeros(3)  # head above layer, in layer, and below layer
            if layer > 0:
                if layer < aq.naq - 1:  # there is a layer above and below
                    h[:] = self.head(
                        x,
                        y,
                        t,
                        layers=[layer - 1, layer, layer + 1],
                        aq=aq,
                        neglect_steady=True,
                    )[:, 0]
                else:
                    h[:2] = self.head(
                        x, y, t, layers=[layer - 1, layer], aq=aq, neglect_steady=True
                    )[:, 0]
            else:  # layer = 0, so top layer
                if aq.naq == 1:  # only one layer
                    h[1:2] = self.head(
                        x, y, t, layers=[layer], aq=aq, neglect_steady=True
                    )[:, 0]
                else:
                    h[1:] = self.head(
                        x, y, t, layers=[layer, layer + 1], aq=aq, neglect_steady=True
                    )[:, 0]
            # this works because c[0] = 1e100 for impermeable top
            qztop = (h[1] - h[0]) / aq.c[layer]
            # TODO: modify for infiltration in top aquifer
            # if layer == 0:
            #    qztop += self.qztop(x, y)
            if layer < aq.naq - 1:
                qzbot = (h[2] - h[1]) / aq.c[layer + 1]
            else:
                qzbot = 0.0
            vz = (
                qzbot + (z - aq.zaqbot[layer]) / aq.Haq[layer] * (qztop - qzbot)
            ) / aq.poraq[layer]
        velo = np.array([vx, vy, vz])

        if self.steady is not None:
            velotimml = self.steady.velocity(x, y, z)
            velo += velotimml

        return velo

    def velocity_array(self, x, y, z, t, show_progress=True, parallel=False):
        """Compute velocity for an array of points.

        Parameters
        ----------
        x : 1d-array
            x values
        y : 1d-array
            y values
        z : 1d-array
            z values
        t : float
            time at which velocity computed
        show_progress : bool
            show computation progress, by default `True`.
        parallel : bool or int, optional
            if `True`, computes velocity grid in parallel using multiprocessing,
            by default `False`. If an integer is provided, it specifies the number of
            processes to use.

        Returns
        -------
        velocity : array
            velocity vector (vx, vy, vz) at each point in grid,
            size (3, len(x))
        """
        x = np.atleast_1d(x)
        y = np.atleast_1d(y)
        z = np.atleast_1d(z)
        npts = len(x)
        v = np.empty((3, npts))
        if not parallel:
            for i in tqdm(range(npts), desc="velocity array", disable=not show_progress):
                try:
                    vv = self.velocomp(x[i], y[i], z[i], t)
                except ZeroDivisionError:
                    vv = np.full((3,), np.nan)
                v[:, i] = vv
        else:
            nproc = mp.cpu_count() // 2 if parallel is True else int(parallel)
            nproc = max(1, nproc)
            responsive_progress = show_progress == "responsive"
            chunksize = 1 if responsive_progress else max(1, npts // (4 * nproc))
            with ProcessPoolExecutor(
                max_workers=nproc,
                initializer=_init_worker,
                initargs=(self,),
            ) as executor:
                results = executor.map(
                    _compute_velocity_mp,
                    x,
                    y,
                    z,
                    repeat(t),
                    chunksize=chunksize,
                )
                if show_progress:
                    results = tqdm(results, total=npts, desc="velocity array")
                for i, result in enumerate(results):
                    v[:, i] = result

        return v

    def velocity_grid(self, xg, yg, zg, t, show_progress=True, parallel=False):
        """Compute velocity grid.

        Parameters
        ----------
        xg : 1d-array
            x values of grid
        yg : 1d-array
            y values of grid
        zg : 1d-array
            z values of grid
        t : float
            time for which grid is returned
        show_progress : bool
            show computation progress, by default `True`.
        parallel : bool or int, optional
            if `True`, computes velocity grid in parallel using multiprocessing,
            by default `False`. If an integer is provided, it specifies the number of
            processes to use.

        Returns
        -------
        velocity : array
            velocity vector (vx, vy, vz) at each point in grid,
            size (3, len(z), len(y), len(x))
        """
        xg = np.atleast_1d(xg)
        yg = np.atleast_1d(yg)
        zg = np.atleast_1d(zg)
        x, y, z = np.meshgrid(xg, yg, zg)
        v = self.velocity_array(
            x.ravel(),
            y.ravel(),
            z.ravel(),
            t,
            show_progress=show_progress,
            parallel=parallel,
        )
        return v.reshape((3, len(yg), len(xg), len(zg))).transpose((0, 3, 1, 2))

    def velo_one(self, x, y, z, t, aq=None, layer_ltype=[0, 0]):
        # implemented for one layer and one time
        vx, vy, vz = self.velocomp(x, y, z, t, aq, layer_ltype)
        return np.array([vx[0], vy[0], vz[0]])

    def headinside(self, elabel, t):
        return self.elementdict[elabel].headinside(t - self.tstart)

    def strength(self, elabel, t):
        return self.elementdict[elabel].strength(t - self.tstart)

    def headalongline(self, x, y, t, layers=None):
        """Head along line or curve.

        Parameters
        ----------
        x : 1D array or list
            x values of line
        y : 1D array or list
            y values of line
        t : float or 1D array or list
            times for which grid is returned
        layers : integer, list or array, optional
            layers for which grid is returned

        Returns
        -------
        h : array size `nlayers, ntimes, nx`
        """
        xg = np.atleast_1d(x)
        yg = np.atleast_1d(y)
        if layers is None:
            Nlayers = self.aq.find_aquifer_data(xg[0], yg[0]).naq
        else:
            Nlayers = len(np.atleast_1d(layers))
        nx = len(xg)
        if len(yg) == 1:
            yg = yg * np.ones(nx)
        t = np.atleast_1d(t)
        h = np.zeros((Nlayers, len(t), nx))
        for i in range(nx):
            h[:, :, i] = self.head(xg[i], yg[i], t, layers)
        return h

    def disvecalongline(self, x, y, t, layers=None):
        """Discharge vector along line or curve.

        Parameters
        ----------
        x : 1D array or list
            x values of line
        y : 1D array or list
            y values of line
        t : float or 1D array or list
            times for which grid is returned
        layers : integer, list or array, optional
            layers for which grid is returned

        Returns
        -------
        q : array size `nlayers, ntimes, nx`
        """
        xg = np.atleast_1d(x)
        yg = np.atleast_1d(y)
        if layers is None:
            nlay = self.aq.find_aquifer_data(xg[0], yg[0]).naq
        else:
            nlay = len(np.atleast_1d(layers))
        nx = len(xg)
        if len(yg) == 1:
            yg = yg * np.ones(nx)
        t = np.atleast_1d(t)
        qx = np.zeros((nlay, len(t), nx))
        qy = np.zeros((nlay, len(t), nx))
        for i in range(nx):
            qx[:, :, i], qy[:, :, i] = self.disvec(xg[i], yg[i], t, layers)
        return qx, qy

    def head_array(self, x, y, t, layers=None, show_progress=True, parallel=False):
        """Head for array of points.

        Parameters
        ----------
        x : 1D array or list
            x values of points
        y : 1D array or list
            y values of points
        t : float or 1D array or list
            times for which grid is returned
        layers : integer, list or array, optional
            layers for which grid is returned
        show_progress : bool
            show computation progress, by default `True`.
        parallel : bool or int, optional
            if `True`, computes head_array in parallel using multiprocessing,
            by default `False`. If an integer is provided, it specifies the number of
            processes to use.

        Returns
        -------
        h : array size `nlayers, ntimes, npoints`
        """
        x = np.atleast_1d(x)
        y = np.atleast_1d(y)
        t = np.atleast_1d(t)
        npts = len(x)
        assert npts == len(y), "x and y must have the same length"
        ntimes = len(t)
        if layers is None:
            nlayers = self.aq.find_aquifer_data(x[0], y[0]).naq
        else:
            nlayers = len(np.atleast_1d(layers))
        h = np.empty((nlayers, ntimes, npts))
        if not parallel:
            for i in tqdm(range(npts), disable=not show_progress, desc="head array"):
                h[:, :, i] = self.head(x[i], y[i], t, layers)
        else:
            nproc = mp.cpu_count() // 2 if parallel is True else int(parallel)
            nproc = max(1, nproc)
            responsive_progress = show_progress == "responsive"
            chunksize = 1 if responsive_progress else max(1, npts // (4 * nproc))
            with ProcessPoolExecutor(
                max_workers=nproc,
                initializer=_init_worker,
                initargs=(self,),
            ) as executor:
                results = executor.map(
                    _compute_head_mp,
                    x,
                    y,
                    repeat(t),
                    repeat(layers),
                    chunksize=chunksize,
                )
                if show_progress:
                    results = tqdm(results, total=npts, desc="head array")
                for i, result in enumerate(results):
                    h[:, :, i] = result
        return h

    def headgrid(
        self,
        xg,
        yg,
        t,
        layers=None,
        printrow=False,
        show_progress=True,
        parallel=False,
    ):
        """Grid of heads.

        Parameters
        ----------
        xg : array
            x values of grid
        yg : array
            y values of grid
        t : list or array
            times for which grid is returned
        layers : integer, list or array, optional
            layers for which grid is returned
        show_progress : bool
            show computation progress, by default `True`.
        parallel : bool or int, optional
            if `True`, computes headgrid in parallel using multithreading,
            by default `False`. If an integer is provided, it specifies the number of
            processes to use.
        printrow : bool, optional

            .. deprecated:: 0.2.0
                prints dot to screen for each row of grid if set to `True`

        Returns
        -------
        h : array size `nlayers, ntimes, ny, nx`

        See Also
        --------
        :func:`~timflow.transient.Model.headgrid2`
        """
        if printrow:
            warn(
                "printrow is deprecated, use show_progress instead",
                category=DeprecationWarning,
                stacklevel=2,
            )
            show_progress = printrow

        nx = len(xg)
        ny = len(yg)
        x, y = np.meshgrid(xg, yg)
        h = self.head_array(
            x.ravel(),
            y.ravel(),
            t,
            layers=layers,
            show_progress=show_progress,
            parallel=parallel,
        )
        return h.reshape((h.shape[0], h.shape[1], ny, nx))

    def headgrid2(
        self,
        x1,
        x2,
        nx,
        y1,
        y2,
        ny,
        t,
        layers=None,
        show_progress=True,
        printrow=False,
        parallel=False,
    ):
        """Grid of heads.

        Parameters
        ----------
        xg : array
            x values are generated as linspace(x1, x2, nx)
        yg : array
            y values are generated as linspace(y1, y2, ny)
        t : list or array
            times for which grid is returned
        layers : integer, list or array, optional
            layers for which grid is returned
        show_progress : bool
            show computation progress, by default `True`.
        parallel : bool or int, optional
            if `True`, computes headgrid in parallel using multiprocessing,
            by default `False`. If an integer is provided, it specifies the number of
            processes to use.
        printrow : boolean, optional

            .. deprecated:: 0.2.0
                prints dot to screen for each row of grid if set to `True`

        Returns
        -------
        h : array size `nlayers, ntimes, ny, nx`

        See Also
        --------
        :func:`~timflow.transient.Model.headgrid`
        """
        xg = np.linspace(x1, x2, nx)
        yg = np.linspace(y1, y2, ny)
        return self.headgrid(
            xg,
            yg,
            t,
            layers,
            show_progress=show_progress,
            printrow=printrow,
            parallel=parallel,
        )

    def disvec_array(self, x, y, t, layers=None, show_progress=True, parallel=False):
        """Discharge vector for array of points.

        Parameters
        ----------
        x : 1D array or list
            x values of points
        y : 1D array or list
            y values of points
        t : float or 1D array or list
            times for which grid is returned
        layers : integer, list or array, optional
            layers for which grid is returned
        show_progress : bool
            show computation progress, by default `True`.
        parallel : bool or int, optional
            if `True`, computes disvec_array in parallel using multiprocessing,
            by default `False`. If an integer is provided, it specifies the number of
            processes to use.

        Returns
        -------
        qx : array size `nlayers, ntimes, npoints`
        qy : array size `nlayers, ntimes, npoints`
        """
        x = np.atleast_1d(x)
        y = np.atleast_1d(y)
        t = np.atleast_1d(t)
        npts = len(x)
        assert npts == len(y), "x and y must have the same length"
        ntimes = len(t)
        if layers is None:
            nlayers = self.aq.find_aquifer_data(x[0], y[0]).naq
        else:
            nlayers = len(np.atleast_1d(layers))
        qx = np.empty((nlayers, ntimes, npts))
        qy = np.empty((nlayers, ntimes, npts))
        if not parallel:
            for i in tqdm(range(npts), disable=not show_progress, desc="disvec array"):
                qx[:, :, i], qy[:, :, i] = self.disvec(x[i], y[i], t, layers)
        else:
            nproc = mp.cpu_count() // 2 if parallel is True else int(parallel)
            nproc = max(1, nproc)
            responsive_progress = show_progress == "responsive"
            chunksize = 1 if responsive_progress else max(1, npts // (4 * nproc))
            with ProcessPoolExecutor(
                max_workers=nproc,
                initializer=_init_worker,
                initargs=(self,),
            ) as executor:
                results = executor.map(
                    _compute_disvec_mp,
                    x,
                    y,
                    repeat(t),
                    repeat(layers),
                    chunksize=chunksize,
                )
                if show_progress:
                    results = tqdm(results, total=npts, desc="disvec array")
                for i, (result_qx, result_qy) in enumerate(results):
                    qx[:, :, i] = result_qx
                    qy[:, :, i] = result_qy
        return qx, qy

    def disvecgrid(
        self,
        x,
        y,
        t,
        layers=None,
        show_progress=True,
        parallel=False,
    ):
        """Compute grid of discharge vectors.

        Parameters
        ----------
        x : array
            x values of grid
        y : array
            y values of grid
        t : list or array
            times for which grid is returned
        layers : integer, list or array, optional
            layers for which grid is returned
        show_progress : bool
            show computation progress, by default `True`.
        parallel : bool or int, optional
            if `True`, computes discharge vector grid in parallel using multiprocessing,
            by default `False`. If an integer is provided, it specifies the number of
            processes to use.

        Returns
        -------
        qx : array size (nlayers, ntimes, ny, nx)
            x component of discharge vector at each point in grid
        qy : array size (nlayers, ntimes, ny, nx)
            y component of discharge vector at each point in grid
        """
        xg = np.atleast_1d(x)
        yg = np.atleast_1d(y)
        nx, ny = len(xg), len(yg)
        x, y = np.meshgrid(xg, yg)
        qx, qy = self.disvec_array(
            x.ravel(),
            y.ravel(),
            t,
            layers=layers,
            show_progress=show_progress,
            parallel=parallel,
        )
        qx = qx.reshape((qx.shape[0], qx.shape[1], ny, nx))
        qy = qy.reshape((qy.shape[0], qy.shape[1], ny, nx))
        return qx, qy

    def inverseLapTran(self, pot, t):
        """Returns array of potentials of len(t) t must be ordered and tmin<=t<=tmax."""
        t = np.atleast_1d(t)
        rv = np.zeros(len(t))
        it = 0
        if t[-1] >= self.tmin:  # Otherwise all zero
            if t[0] < self.tmin:
                it = np.argmax(t >= self.tmin)
            for n in range(self.nint):
                if n == self.nint - 1:
                    tp = t[(t >= self.tintervals[n]) & (t <= self.tintervals[n + 1])]
                else:
                    tp = t[(t >= self.tintervals[n]) & (t < self.tintervals[n + 1])]
                nt = len(tp)
                if nt > 0:  # if all values zero, don't do inverse transform
                    # Not needed anymore: if np.abs(pot[n*self.npint]) > 1e-20:
                    # If there is a zero item, zero should be returned;
                    # funky enough this can be done with a
                    # straight equal comparison
                    if not np.any(pot[n * self.npint : (n + 1) * self.npint] == 0.0):
                        rv[it : it + nt] = invlap(
                            tp,
                            self.tintervals[n + 1],
                            pot[n * self.npint : (n + 1) * self.npint],
                            self.M,
                        )
                    it = it + nt
        return rv

    def solve(self, printmat=0, sendback=0, silent=False):
        """Compute solution."""
        # Initialize elements
        self.initialize()
        # Compute number of equations
        self.neq = np.sum([e.nunknowns for e in self.elementlist])
        if silent is False:
            print("self.neq ", self.neq)
        if self.neq == 0:
            if silent is False:
                print("No unknowns. Solution complete")
            return
        mat = np.empty((self.neq, self.neq, self.npval), dtype=complex)
        rhs = np.empty((self.neq, self.ngvbc, self.npval), dtype=complex)
        ieq = 0
        for e in self.elementlist:
            if e.nunknowns > 0:
                (
                    mat[ieq : ieq + e.nunknowns, :, :],
                    rhs[ieq : ieq + e.nunknowns, :, :],
                ) = e.equation()
                ieq += e.nunknowns
        if printmat:
            return mat, rhs
        for i in range(self.npval):
            sol = np.linalg.solve(mat[:, :, i], rhs[:, :, i])
            icount = 0
            for e in self.elementlist:
                for j in range(e.nunknowns):
                    e.parameters[:, j, i] = sol[icount, :]
                    icount += 1
                e.run_after_solve()
        if silent is False:
            print("solution complete")
        elif (silent == "dot") or (silent == "."):
            print(".", end="", flush=True)
        if sendback:
            return sol
        return

    def aquifer_summary(self):
        """Return DataFrame with summary of aquifer(s) parameters in model.

        Returns
        -------
        pandas.DataFrame
            dataframe with summary of aquifer(s) parameters
        """
        if type(self) is Model:
            raise NotImplementedError(
                "aquifer_summary is not supported for the base Model class; "
                "use ModelMaq, Model3D instead."
            )
        aqs = {}
        if not isinstance(self.aq, SimpleAquifer):
            aqs["background"] = self.aq.summary()
        for name, iaq in self.aq.inhomdict.items():
            aqs[name] = iaq.summary()
        return pd.concat(aqs, axis=0)


class ModelMaq(Model):
    """Create model specifying a multi-aquifer sequence of aquifer-leakylayer-etc.

    Parameters
    ----------
    kaq : float, array or list
        hydraulic conductivity of each aquifer from the top down
        if float, hydraulic conductivity is the same in all aquifers
    z : array or list
        elevation tops and bottoms of the aquifers from the top down
        leaky layers may have zero thickness
        if top='conf': length is 2 * number of aquifers
        if top='semi': length is 2 * number of aquifers + 1 as top
        of leaky layer on top of systems needs to be specified
    c : float, array or list
        resistance of leaky layers from the top down
        if float, resistance is the same for all leaky layers
        if top='conf': length is number of aquifers - 1
        if top='semi': length is number of aquifers
    Saq : float, array or list
        specific storage of all aquifers
        if float, sepcific storage is same in all aquifers
        if phreatictop is True and topboundary is 'conf', Saq of top
        aquifer is phreatic storage coefficient (and not multiplied
        with the layer thickness)
    Sll : float, array or list
        specific storage of all leaky layers
        if float, sepcific storage is same in all leaky layers
        if phreatictop is True and topboundary is 'semi', Sll of top
        leaky layer is phreatic storage coefficient (and not multiplied
        with the layer thickness)
    leffaq : float, array or list
        loading efficiency of the aquifer
        only used when topboundary='semi' and hstar varies with time
    leffll : float, array or list
        loading efficiency of the leaky layer
        only used when topboundary='semi' and hstar varies with time
    topboundary : string, 'confined', 'phreatic', 'semi', or 'leaky' (default is 'conf')
        indicating whether the top is confined ('con' is enough), phreatic ('phr' is
        enough), semi-confined ('sem' is enough), or a leaky layer ('lea' is enough).
        When phreatic, the storage coefficient (Saq) of the top model layer is
        treated as phreatic storage (and not multiplied with the aquifer thickness)
    tmin : scalar
        the minimum time for which heads can be computed after any change
        in boundary condition.
    tmax : scalar
        the maximum time for which heads can be computed
    tstart : scalar
        time at start of simulation (default 0)
    M : integer
        the number of terms to be used in the numerical inversion algorithm.
        10 is usually sufficient. If drawdown curves appear to oscillate,
        more terms may be needed, but this seldom happens.
    steady : optional instance of a solved timflow.steady model
        a timflow.steady model may be included to add steady-state flow
    """

    def __init__(
        self,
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
        phreatictop=None,
        tmin=1,
        tmax=10,
        tstart=0,
        M=10,
        steady=None,
    ):
        if phreatictop is None:
            phreatictop = False
            if topboundary[:3] == "phr":
                phreatictop = True
        else:  # phreatictop is not None
            warn(
                "'phreatictop' is deprecated and will be removed in a future version. "
                "'phreatictop' is set to False unless topboundary='phreatic'.",
                DeprecationWarning,
                stacklevel=2,
            )
        kaq, Haq, Hll, c, Saq, Sll, leffaq, leffll, poraq, porll, ltype = param_maq(
            kaq, z, c, Saq, Sll, leffaq, leffll, poraq, porll, topboundary, phreatictop
        )
        super().__init__(
            kaq,
            z,
            Haq,
            Hll,
            c,
            Saq,
            Sll,
            leffaq,
            leffll,
            poraq,
            porll,
            ltype,
            topboundary,
            phreatictop,
            tmin,
            tmax,
            tstart,
            M,
            steady=steady,
        )
        self.name = "ModelMaq"


class Model3D(Model):
    """Create a multi-layer model object consisting of many aquifer layers.

    The
    resistance between the layers is computed from the vertical hydraulic conductivity
    of the layers.

    Parameters
    ----------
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
    Saq : float, array or list
        specific storage of all aquifers layers
        if float, sepcific storage is same in all aquifers layers
        if phreatictop is True and topboundary is 'conf', Saq of top
        aquifer is phreatic storage coefficient (and not multiplied
        with the layer thickness)
    kzoverkh : float
        vertical anisotropy ratio vertical k divided by horizontal k
        if float, value is the same for all layers
        length is number of layers
    leffaq : float, array or list
        loading efficiency of the aquifer
        only used when topboundary='semi' and hstar varies with time
    leffll : float, array or list
        loading efficiency of the leaky layer
        only used when topboundary='semi' and hstar varies with time
    topboundary : string, 'confined', 'phreatic', or 'semi' (default is 'conf')
        indicating whether the top is confined ('con' is enough), phreatic
        ('phr' is enough) or semi-confined ('sem' is enough).
        When 'phreatic', the storage coefficient (Saq) of the top model layer is
        treated as phreatic storage (and not multiplied with the aquifer thickness)
        When 'semi', the topres and topthick must be specified.
    topres : float
        resistance of top semi-confining layer, only read if topboundary='semi'
    topthick: float
        thickness of top semi-confining layer, only read if topboundary='semi'
    topres : float
        resistance of top semi-confining layer, only read if topboundary='semi'
    topthick: float
        thickness of top semi-confining layer, only read if topboundary='semi'
    tmin : scalar
        the minimum time for which heads can be computed after any change
        in boundary condition.
    tmax : scalar
        the maximum time for which heads can be computed.
    tstart : scalar
        time at start of simulation (default 0)
    M : integer (default 10)
        the number of terms to be used in the numerical inversion algorithm.
        10 is usually sufficient. If drawdown curves appear to oscillate,
        more terms may be needed, but this seldom happens.
    steady : optional instance of a solved timflow.steady model
        a timflow.steady model may be included to add steady-state flow
    """

    def __init__(
        self,
        kaq=1,
        z=[4, 3, 2, 1],
        Saq=0.001,
        kzoverkh=0.1,
        leffaq=0,
        leffll=0,
        poraq=0.3,
        topboundary="conf",
        phreatictop=None,
        topres=0,
        topthick=0,
        topSll=0,
        toppor=0.3,
        tmin=1,
        tmax=10,
        tstart=0,
        M=10,
        steady=None,
    ):
        """Z must have the length of the number of layers + 1."""
        if phreatictop is None:
            phreatictop = False
            if topboundary[:3] == "phr":
                phreatictop = True
        else:  # phreatictop is not None
            warn(
                "'phreatictop' is deprecated and will be removed in a future version. "
                "'phreatictop' is set to False unless topboundary='phreatic'.",
                DeprecationWarning,
                stacklevel=2,
            )
        kaq, Haq, Hll, c, Saq, Sll, leffaq, leffll, poraq, porll, ltype, z = param_3d(
            kaq,
            z,
            Saq,
            kzoverkh,
            leffaq,
            leffll,
            poraq,
            phreatictop,
            topboundary,
            topres,
            topthick,
            topSll,
            toppor,
        )
        super().__init__(
            kaq,
            z,
            Haq,
            Hll,
            c,
            Saq,
            Sll,
            leffaq,
            leffll,
            poraq,
            porll,
            ltype,
            topboundary,
            phreatictop,
            tmin,
            tmax,
            tstart,
            M,
            kzoverkh,
            model3d=True,
            steady=steady,
        )
        self.name = "Model3D"


class ModelXsection(Model):
    r"""Model class for cross-section models.

    Parameters
    ----------
    naq : integer
        number of aquifers
    tmin : float
        the minimum time for which heads can be computed after any change
        in boundary condition.
    tmax : float
        the maximum time for which heads can be computed.
    tstart : float, optional
        time at start of simulation (default 0)
    M : integer, optional
        the number of terms to be used in the numerical inversion algorithm.
        10 is usually sufficient.
    steady : timflow.steady.Model
        a timflow.steady model may be included to add a steady-state flow result to
        the computed solution.

    Notes
    -----
    A `ModelXsection` may consist of an arbitrary number of `Xsection3D` or
    `XsectionMaq` sections. The combined domain of all sections must span from $x =
    -\infty$ to $x = +\infty$, with no gaps.
    """

    def __init__(
        self,
        naq=1,
        tmin=1,
        tmax=10,
        tstart=0,
        M=10,
        steady=None,
    ):
        self.elementlist = []
        self.elementdict = {}
        self.vbclist = []  # variable boundary condition 'v' elements
        self.zbclist = []  # zero and constant boundary condition 'z' elements
        self.gbclist = []  # given boundary condition 'g' elements
        # note: given bc elements don't have any unknowns
        self.tmin = tmin
        self.tmax = tmax
        self.tstart = tstart
        self.M = M
        self.aq = SimpleAquifer(self, naq)
        self.compute_laplace_parameters()
        self.name = "ModelXsection"
        self.steady = steady
        if self.steady is not None:
            self.steady.solve()

        self.plots = PlotTransientXsection(self)
        self.plot = self.plots.xsection
        self.name = "ModelXsection"
        self.model_type = "transient"

        self.initialized = False

    def check_inhoms(self):
        """Check inhoms.

        Checks that the number of aquifers in each inhomogeneity matches the number of
        aquifers in the model, and whether the inhoms span from -inf to inf.

        """
        if not self.aq.inhomdict:
            return
        # check aquifers
        naqs = {}
        for inhom in self.aq.inhomdict.values():
            naqs[inhom.name] = inhom.naq
        check = np.array(list(naqs.values())) == self.aq.naq
        if not check.all():
            raise ValueError(f"Number of aquifers does not match {self.aq.naq}:\n{naqs}")
        # check -inf to inf
        x1list = np.sort([inhom.x1 for inhom in self.aq.inhomdict.values()])
        x2list = np.sort([inhom.x2 for inhom in self.aq.inhomdict.values()])
        xmin = x1list.min()
        xmax = x2list.max()
        if not (np.isinf(xmin) and np.sign(xmin) < 0):
            raise ValueError(
                f"XsectionModel boundary error: left-most boundary must be at x=-np.inf, "
                f"got x={xmin}. "
                f"(Model may consist of multiple Xsections, but their combined "
                f"domain must span from -∞ to +∞)"
            )

        if not (np.isinf(xmax) and np.sign(xmax) > 0):
            raise ValueError(
                f"XsectionModel boundary error: right-most boundary must be at "
                f"x=+np.inf, got x={xmax}. "
                f"(Model may consist of multiple Xsections, but their combined "
                f"domain must span from -∞ to +∞)"
            )
        # check domain for gaps
        if not np.allclose(x1list[1:], x2list[:-1]):
            mask = (x1list[1:] - x2list[:-1]) > 1e-10
            x1missing = x1list[1:][mask]
            x2missing = x2list[:-1][mask]
            msg = [f"{ix1}-{ix2}" for ix1, ix2 in zip(x2missing, x1missing, strict=True)]
            raise ValueError(
                "XsectionModel boundary error: missing section(s) between: "
                + ", ".join(msg)
            )

        # # shared boundary check
        # # NOTE: does not deal with nested inhoms
        # xcoords = np.concatenate(
        #     [(inhom.x1, inhom.x2) for inhom in self.aq.inhomdict.values()]
        # )
        # xcoords.sort()
        # if not np.all(np.diff(xcoords[1:-1])[::2] < 1e-10):
        #     raise ValueError("Not all inhomogeneities have shared boundaries.")

    def check_elements(self):
        """Check elements.

        Checks that no elements are located exactly on the boundaries between
        inhomogeneities.
        """
        if self.aq.inhomdict and len(self.elementlist) == 0:
            return
        x1list = np.sort([inhom.x1 for inhom in self.aq.inhomdict.values()])
        x2list = np.sort([inhom.x2 for inhom in self.aq.inhomdict.values()])
        elements = [e for e in self.elementlist if not e.inhomelement]
        mask = np.isin([e.xc.squeeze() for e in elements], x1list) | np.isin(
            [e.xc.squeeze() for e in elements], x2list
        )
        if mask.any():
            elems = [str(e) for e, m in zip(elements, mask, strict=True) if m]
            raise ValueError(
                "Elements cannot be located exactly on the boundaries between "
                "inhomogeneities.\nConsider nudging the location(s) of the following "
                "element(s) (by e.g. 1e-6):\n- " + "\n- ".join(elems)
            )

    def initialize(self):
        self.check_inhoms()
        super().initialize()
        self.check_elements()
        self.initialized = True
