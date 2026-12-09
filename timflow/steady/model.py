"""Timflow steady-state models.

Defines `Model`, `ModelMaq`, and `Model3D` to construct aquifer systems
and solve for heads and flows.

Example::

    ml = ModelMaq(kaq=[10, 20], z=[20, 12, 10, 0], c=[1000])
    # ... add elements
    ml.solve()
"""

import json
import multiprocessing as mp
import warnings
from concurrent.futures import ProcessPoolExecutor
from itertools import repeat
from pathlib import Path
from typing import Any, TypeVar

import numpy as np
import pandas as pd
from scipy.integrate import quad_vec
from tqdm import tqdm

from timflow.steady.aquifer import Aquifer, SimpleAquifer
from timflow.steady.aquifer_parameters import param_3d, param_maq
from timflow.steady.base_io import BaseIO, import_class, store_input
from timflow.steady.constant import ConstantStar
from timflow.steady.plots import PlotSteady, PlotSteadyXsection
from timflow.version import __version__

__all__ = ["Model", "ModelMaq", "Model3D", "ModelXsection"]

T = TypeVar("T")

_WORKER_STATE = {"model": None}


def _init_worker(model):
    """Initialize a single model instance per worker process."""
    _WORKER_STATE["model"] = model


def _compute_head_mp(xi, yi, layers):
    """Helper function for parallel computation of head_array."""
    return _WORKER_STATE["model"].head(xi, yi, layers=layers)


def _compute_velocity_mp(xi, yi, zi):
    """Helper function for parallel computation of velocity_array."""
    try:
        vv = _WORKER_STATE["model"].velocomp(xi, yi, zi)
    except (ZeroDivisionError, ValueError):
        vv = np.full((3,), np.nan)
    return vv


def _compute_disvec_mp(xi, yi, layers):
    """Helper function for parallel computation of disvec_array."""
    return _WORKER_STATE["model"].disvec(xi, yi, layers=layers)


class Model(BaseIO):
    """Create a model consisting of an arbitrary sequence of aquifers and leaky layers.

    Notes
    -----
    Use ModelMaq for regular sequence of aquifers and leaky layers.
    Use Model3D for multi-layer model of a single aquifer.

    Parameters
    ----------
    kaq : array
        hydraulic conductivity of each aquifer from the top down
    z : array
        elevation tops and bottoms of all layers
        layers may have zero thickness
    c : array
        resistance between two consecutive aquifer layers
        if ltype[0]='a': length is number of aquifers - 1
        if ltype[0]='l': length is number of aquifers
    poraq : array
        porosity of all aquifer layers
    porll : array
        porosity of all leaky layers
    ltype : array of characters
        array indicating for each layer whether it is
        'a' aquifer layer
        'l' leaky layer
    hstar : float, optional
        head above the top leaky layer, only used if top is semi-confined.
    """

    def __init__(self, kaq, z, c, poraq, porll, ltype, model3d=False, hstar=None):
        # All input variables are numpy arrays
        # That should be checked outside this function
        self.elementlist = []
        self.elementdict = {}  # only elements that have a label
        self.aq = Aquifer(self, kaq, c, z, poraq, porll, ltype, model3d=model3d)
        self.name = "Model"
        self.model_type = "steady"  # Model type for plotting and other purposes

        if self.aq.ltype[0] == "l":
            self.aq.topbc = ConstantStar(self, hstar, aq=self.aq)

        self.plots = PlotSteady(self)
        self.initialized = False

    def to_dict(self) -> dict[str, Any]:
        """Serialize model to dict, including elements and inhomogeneities.

        Returns
        -------
        dict
            Dictionary containing the serialized model data.
        """
        data = super().to_dict()

        # inhomogeneities
        data["inhoms"] = {
            name: inhom.to_dict() for name, inhom in self.aq.inhomdict.items()
        }

        # elements
        # exclude some elements because they are always recreated by the model
        # this includes inhomelements and the list below.
        exclude_elements = ["AreaSinkInhom", "ConstantStar", "XsectionAreaSink"]
        data["elements"] = [
            e.to_dict()
            for e in self.elementlist
            if not e.inhomelement and e.name not in exclude_elements
        ]

        # store timflow version number
        data["version"] = __version__

        return data

    def to_json(self, filepath: str | Path) -> None:
        """
        Write the constructor arguments to a JSON-file.

        :param filepath: Filepath for the to be created JSON-file.
        """
        with open(filepath, "w") as f:
            f.write(json.dumps(self.to_dict(), indent=2))

    @classmethod
    def from_dict(
        cls: type[T],
        data: dict[str, Any],
        solve: bool = True,
        **overrides: Any,
    ) -> T:
        """Load model from dict, including elements and inhomogeneities.

        Parameters
        ----------
        data : dict
            Dictionary containing the serialized model data.
        solve : bool, optional
            Whether to solve the model after reconstruction. Default is True.
        overrides : dict, optional
            Additional keyword arguments to override parameters during reconstruction.

        Returns
        -------
        Model
            An instance of the model reconstructed from the dictionary.
        """
        # 1. Reconstruct the base model
        model = super().from_dict(data, **overrides)

        # 2. Reconstruct inhomogeneities
        for _, inhom_data in data.get("inhoms", {}).items():
            inhom_class = import_class(inhom_data["_type"])
            inhom_class.from_dict(inhom_data, model=model)

        # 3. Reconstruct elements
        for elem_data in data.get("elements", []):
            element_class = import_class(elem_data["_type"])
            element_class.from_dict(elem_data, model=model)

        # Optionally solve
        if solve:
            model.solve(silent=True)
        return model

    @classmethod
    def from_json(cls: type[T], filepath: Path | str, solve: bool = True) -> T:
        """Load model from JSON file, including elements and inhomogeneities.

        Parameters
        ----------
        filepath : Path or str
            Path to the JSON file to load.
        solve : bool, optional
            Whether to solve the model after loading. Default is True.

        Returns
        -------
        Model
            An instance of the model loaded from the JSON file.
        """
        try:
            with open(filepath, "r", encoding="utf-8") as f:
                data = json.load(f)
        except json.JSONDecodeError as e:
            raise ValueError(f"Invalid JSON in {filepath}: {e}") from e

        # Check file version against current timflow version
        file_version = data.get("version", "unknown")
        if file_version != __version__:
            warnings.warn(
                f"Version mismatch: file is {file_version}, current is {__version__}, "
                "compatibility is not guaranteed.",
                UserWarning,
                stacklevel=2,
            )
        if "elements" not in data:
            data["elements"] = []  # Default to empty list
        if "inhoms" not in data:
            data["inhoms"] = {}  # Default to empty dict
        return cls.from_dict(data, solve=solve)

    def initialize(self):
        # remove inhomogeneity elements (they are added again)
        self.elementlist = [e for e in self.elementlist if not e.inhomelement]
        self.aq.initialize()
        for e in self.elementlist:
            e.initialize()
        self.initialized = True

    def add_element(self, e):
        self.elementlist.append(e)
        if e.label is not None:
            self.elementdict[e.label] = e
        self.initialized = False

    def remove_element(self, e):
        """Remove element `e` from model."""
        if e.label is not None:
            self.elementdict.pop(e.label)
        self.elementlist.remove(e)
        self.initialized = False

    def potential(self, x, y, aq=None):
        if aq is None:
            aq = self.aq.find_aquifer_data(x, y)
        pot = np.zeros(aq.naq)
        for e in aq.elementlist:
            pot += e.potential(x, y, aq)
        rv = np.sum(pot * aq.eigvec, 1)
        if aq.ltype[0] == "l":
            # potential for head above leaky layer
            rv += aq.constantstar.potstar
        return rv

    def disvec(self, x, y, layers=None, aq=None):
        """Discharge vector at `x`, `y`.

        Returns
        -------
        qxqy : array size (2, naq)
            first row is Qx in each aquifer layer, second row is Qy

        """
        if aq is None:
            aq = self.aq.find_aquifer_data(x, y)
        rv = np.zeros((2, aq.naq))
        for e in aq.elementlist:
            rv += e.disvec(x, y, aq)
        rv = np.sum(rv[:, np.newaxis, :] * aq.eigvec, 2)
        if layers is None:
            return rv
        else:
            return rv[:, np.atleast_1d(layers)]

    def normflux(self, x, y, theta):
        """Flux at point x, y in direction of angle theta.

        Parameters
        ----------
        x : float
        y : float
        theta : float
            angle for which to calculate flux,
            defined relative to positive x-axis.

        Returns
        -------
        flux
            flux in direction theta
        """
        qxqy = self.disvec(x, y)
        cosnorm = np.cos(theta)
        sinnorm = np.sin(theta)
        return cosnorm * qxqy[0] + sinnorm * qxqy[1]

    def _normflux_integrand(self, s, theta_norm, x1, y1):
        x = s * np.cos(theta_norm - np.pi / 2) + x1
        y = s * np.sin(theta_norm - np.pi / 2) + y1
        return self.normflux(x, y, theta_norm)

    def intnormflux_segment(self, x1, y1, x2, y2, method="legendre", ndeg=10):
        """Integrated normal (perpendicular) flux over specified line segment.

        Flux to the left is positive when going from (x1, y1) to (x2, y2).

        Parameters
        ----------
        x1 : float
        y1 : float
        x2 : float
        y2 : float
        method : str, optional
            integration method, either "quad" (numerical integration using scipy)
            or "legendre" (approximate integral using Gauss-Legendre quadrature),
            by default "legendre".
        ndeg : int, optional
            degree for legendre polynomial, by default 10,
            only used when method="legendre"

        Returns
        -------
        Qn : np.array
            integrated normal flux along specified line
        """
        z1 = x1 + y1 * 1j
        z2 = x2 + y2 * 1j
        normvec = (z2 - z1) / np.abs(z2 - z1) * np.exp(-np.pi * 1j / 2)
        theta_norm = np.angle(normvec) - np.pi
        L = np.abs(z2 - z1)
        if method == "quad":
            return quad_vec(
                self._normflux_integrand,
                0,
                L,
                args=(theta_norm, x1, y1),
            )[0]
        if method == "legendre":
            Xleg, wleg = np.polynomial.legendre.leggauss(ndeg)
            z = 0.5 * Xleg * (z2 - z1) + 0.5 * (z1 + z2)
            x = z.real
            y = z.imag
            qn = 0.0
            for i in range(ndeg):
                qn += wleg[i] * self.normflux(x=x[i], y=y[i], theta=theta_norm)
            return L * qn / 2.0

    def intnormflux(self, xy, method="legendre", ndeg=10):
        """Integrated normal (perpendicular) flux over polyline.

        Computes the flux per segment and per aquifer. Flux to the left is positive
        when going from (x1, y1) to (x2, y2).

        Parameters
        ----------
        xy : list [(x0, y0), (x1, y1),... , (xn, yn)] or 2D array
            if 2D-array, x in first column and y in second column
        method : str, optional
            integration method, either "quad" (numerical integration using scipy)
            or "legendre" (approximate integral using Gauss-Legendre quadrature),
            by default "legendre".
        ndeg : int, optional
            degree for legendre polynomial, by default 10,
            only used when method="legendre"

        Returns
        -------
        Qn : np.array of shape (naq, nsegments)
            integrated normal flux along specified polyline

        Examples
        --------
        Total flow across polyline can be obtained using:

        >>> np.sum(Qn)

        Total flow across segments summed over aquifers using

        >>> np.sum(Qn, axis=0)
        """
        xy = np.array(xy)  # convert to array
        if np.all(xy[-1] == xy[0]):
            Nsides = len(xy) - 1
        else:
            Nsides = len(xy)
        Qn = np.zeros((self.aq.naq, Nsides))
        for i in range(len(xy) - 1):
            x0, y0 = xy[i]
            x1, y1 = xy[i + 1]
            Qn[:, i] += self.intnormflux_segment(x0, y0, x1, y1, method=method, ndeg=ndeg)
        return Qn

    def qztop(self, x, y, aq=None):
        if aq is None:
            aq = self.aq.find_aquifer_data(x, y)
        rv = 0.0
        if aq.ltype[0] == "a":  # otherwise recharge cannot be added
            for e in aq.elementlist:
                rv += e.qztop(x, y, aq)
        return rv

    def head(self, x, y, layers=None, aq=None):
        """Head at `x`, `y`.

        Returns
        -------
        h : array length `naq` or `len(layers)`
            head in all `layers` (if not `None`),
            or all layers of aquifer (otherwise)
        """
        if aq is None:
            aq = self.aq.find_aquifer_data(x, y)
        rv = self.potential(x, y, aq) / aq.T
        if layers is None:
            return rv
        else:
            return rv[layers]

    def head_array(self, x, y, layers=None, show_progress=True, parallel=False):
        """Head for array of points.

        Parameters
        ----------
        x : 1D array or list
            x values of points
        y : 1D array or list
            y values of points
        layers : integer, list or array, optional
            layers for which grid is returned
        show_progress : bool
            show computation progress, by default `True`.
        parallel : bool or int, optional
            if `True`, computes head_array in parallel using multiprocessing,
            by default `False`. If an integer is provided, it is interpreted as the
            number of processes to use.

        Returns
        -------
        h : array
            heads array with size (nlayers, npoints)
        """
        x = np.atleast_1d(x)
        y = np.atleast_1d(y)
        npts = len(x)
        assert npts == len(y), "x and y must have the same length"
        if layers is None:
            nlayers = self.aq.find_aquifer_data(x[0], y[0]).naq
        else:
            nlayers = len(np.atleast_1d(layers))
        h = np.empty((nlayers, npts))
        if not parallel:
            for i in tqdm(range(npts), disable=not show_progress):
                h[:, i] = self.head(x[i], y[i], layers)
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
                    repeat(layers),
                    chunksize=chunksize,
                )
                if show_progress:
                    results = tqdm(results, total=npts, desc="head array")
                for i, result in enumerate(results):
                    h[:, i] = result
        return h

    def headgrid(
        self, xg, yg, layers=None, printrow=False, show_progress=True, parallel=False
    ):
        """Grid of heads.

        Parameters
        ----------
        xg : 1d-array
            x values of grid
        yg : 1d-array
            y values of grid
        layers : integer, list or array, optional
            layers for which grid is returned
        show_progress : bool
            show computation progress, by default `True`.
        parallel : bool or int, optional
            if `True`, computes headgrid in parallel using multiprocessing,
            by default `False`. If an integer is provided, it is interpreted as the
            number of processes to use.
        printrow : bool, optional

            .. deprecated:: 0.2.0
                prints dot to screen for each row of grid if set to `True`

        Returns
        -------
        h : array size `nlayers, ny, nx`

        See Also
        --------
        :func:`~timflow.steady.Model.head_array`
        :func:`~timflow.steady.Model.headgrid2`
        """
        if printrow:
            warnings.warn(
                "printrow is deprecated, use show_progress instead",
                category=DeprecationWarning,
                stacklevel=2,
            )
            show_progress = printrow
        x, y = np.meshgrid(xg, yg)
        h = self.head_array(
            x.ravel(),
            y.ravel(),
            layers=layers,
            show_progress=show_progress,
            parallel=parallel,
        )
        return h.reshape((h.shape[0], len(yg), len(xg)))

    def headgrid2(
        self,
        x1,
        x2,
        nx,
        y1,
        y2,
        ny,
        layers=None,
        show_progress=True,
        printrow=False,
        parallel=False,
    ):
        """Grid of heads.

        Parameters
        ----------
        x1, x2, nx :
            x values are generated as linspace(x1, x2, nx)
        y1, y2, ny :
            y values are generated as linspace(y1, y2, ny)
        layers : integer, list or array, optional
            layers for which grid is returned
        show_progress : bool
            show computation progress, by default `True`.
        parallel : bool or int, optional
            if `True`, computes headgrid in parallel using multiprocessing,
            by default `False`. If an integer is provided, it is interpreted as the
            number of processes to use.
        printrow : boolean, optional

            .. deprecated:: 0.2.0
                prints dot to screen for each row of grid if set to `True`

        Returns
        -------
        h : array size `nlayers, ny, nx`

        See Also
        --------
        :func:`~timflow.steady.Model.head_array`
        :func:`~timflow.steady.Model.headgrid`
        """
        xg, yg = np.linspace(x1, x2, nx), np.linspace(y1, y2, ny)
        return self.headgrid(
            xg,
            yg,
            layers=layers,
            printrow=printrow,
            show_progress=show_progress,
            parallel=parallel,
        )

    def headalongline(self, x, y, layers=None):
        """Head along line or curve.

        Parameters
        ----------
        x : array
            x values of line
        y : array
            y values of line
        layers : integer, list or array, optional
            layers for which grid is returned

        Returns
        -------
        h : array size `nlayers, nx`
        """
        xg, yg = np.atleast_1d(x), np.atleast_1d(y)
        if layers is None:
            Nlayers = self.aq.find_aquifer_data(xg[0], yg[0]).naq
        else:
            Nlayers = len(np.atleast_1d(layers))
        nx = len(xg)
        if len(yg) == 1:
            yg = yg * np.ones(nx)
        h = np.zeros((Nlayers, nx))
        for i in range(nx):
            h[:, i] = self.head(xg[i], yg[i], layers)
        return h

    def disvec_array(self, x, y, layers=None, show_progress=True, parallel=False):
        """Discharge vector for array of points.

        Parameters
        ----------
        x : 1D array or list
            x values of points
        y : 1D array or list
            y values of points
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
        qx : array size `nlayers, npoints`
        qy : array size `nlayers, npoints`
        """
        x = np.atleast_1d(x)
        y = np.atleast_1d(y)
        npts = len(x)
        assert npts == len(y), "x and y must have the same length"
        if layers is None:
            nlayers = self.aq.find_aquifer_data(x[0], y[0]).naq
        else:
            nlayers = len(np.atleast_1d(layers))
        qx = np.empty((nlayers, npts))
        qy = np.empty((nlayers, npts))
        if not parallel:
            for i in tqdm(range(npts), disable=not show_progress, desc="disvec array"):
                qx[:, i], qy[:, i] = self.disvec(x[i], y[i], layers)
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
                    repeat(layers),
                    chunksize=chunksize,
                )
                if show_progress:
                    results = tqdm(results, total=npts, desc="disvec array")
                for i, result in enumerate(results):
                    qx[:, i], qy[:, i] = result
        return qx, qy

    def disvecgrid(
        self,
        xg,
        yg,
        layers=None,
        show_progress=True,
        parallel=False,
    ):
        """Compute grid of discharge vectors.

        Parameters
        ----------
        xg : 1d-array
            x values of grid
        yg : 1d-array
            y values of grid
        layers : integer, list or array, optional
            layers for which grid is returned
        show_progress : bool
            show computation progress, by default `True`.
        parallel : bool or int, optional
            if `True`, computes discharge vector grid in parallel using multiprocessing,
            by default `False`. If an integer is provided, it is interpreted as the
            number of processes to use.

        Returns
        -------
        qx : array size (Nlayers, ny, nx)
            x component of discharge vector at each point in grid
        qy : array size (Nlayers, ny, nx)
            y component of discharge vector at each point in grid
        """
        x, y = np.meshgrid(xg, yg)
        qx, qy = self.disvec_array(
            x.ravel(),
            y.ravel(),
            layers=layers,
            show_progress=show_progress,
            parallel=parallel,
        )
        nlayers = qx.shape[0]
        return qx.reshape((nlayers, len(yg), len(xg))), qy.reshape(
            (nlayers, len(yg), len(xg))
        )

    def disvecalongline(self, x, y, layers=None):
        """Compute discharge vector along line.

        Notes
        -----
        Assumes same number of layers for each x and y.
        Layers may be None or list of layers for which head is computed.

        Returns
        -------
        Qx
            [Nlayers,len(x)]
        Qy
            [Nlayers,len(x)]
        """
        xg, yg = np.atleast_1d(x), np.atleast_1d(y)
        if layers is None:
            nlayers = self.aq.find_aquifer_data(xg[0], yg[0]).naq
        else:
            nlayers = len(np.atleast_1d(layers))
        nx = len(xg)
        if len(yg) == 1:
            yg = yg * np.ones(nx)
        Qx = np.zeros((nlayers, nx))
        Qy = np.zeros((nlayers, nx))
        for i in range(nx):
            Qx[:, i], Qy[:, i] = self.disvec(xg[i], yg[i], layers)
        return Qx, Qy

    def stream_function(self, x, radial=False):
        """Stream function along line x (or r).

        Only applicable to models where flow is 1D (along a line), e.g. flow in a
        vertical cross-section or flow in a radially symmetric model.

        Parameters
        ----------
        x : array
            x values of line
        radial : bool, optional
            if `True`, assumes that flow is radially symmetric and multiplies result
            by x, by default `False`

        Returns
        -------
        stream_function : array
            stream function along line, size (2*naq, len(x))
        zflow : array
            z values of flow grid, size (2*naq,)
        """
        naq = self.aq.naq
        nx = len(x)
        Qx = self.disvecalongline(x, np.zeros_like(x))[0]  # only Qx
        if radial:
            Qx *= x
        zflow = np.empty(2 * naq)
        for i in range(self.aq.naq):
            aq = self.aq.find_aquifer_data(x[0], 0)  # use first x as reference
            zflow[2 * i] = aq.zaqtop[i]
            zflow[2 * i + 1] = aq.zaqbot[i]
        Qx = Qx[::-1]  # set upside down
        Qxgrid = np.empty((2 * naq, nx))
        Qxgrid[0] = 0
        for i in range(naq - 1):
            Qxgrid[2 * i + 1] = Qxgrid[2 * i] - Qx[i]
            Qxgrid[2 * i + 2] = Qxgrid[2 * i + 1]
        Qxgrid[-1] = Qxgrid[-2] - Qx[-1]
        Qxgrid = Qxgrid[::-1]  # index 0 at top
        return Qxgrid, zflow

    def velocity(self, x, y, z):
        """Compute velocity at point x, y, z.

        Parameters
        ----------
        x : float
        y : float
        z : float

        Returns
        -------
        velocity : array
            velocity vector (vx, vy, vz) at point x, y, z
        """
        return self.velocomp(x, y, z)

    def velocity_array(self, x, y, z, show_progress=True, parallel=False):
        """Compute velocity grid.

        Parameters
        ----------
        x : 1d-array
            x values
        y : 1d-array
            y values
        z : 1d-array
            z values
        show_progress : bool
            show computation progress, by default `True`.
        parallel : bool or int, optional
            if `True`, computes velocity grid in parallel using multi processing,
            by default `False`. If an integer is provided, it is interpreted
            as the number of processes to use.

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
        assert npts == len(y) == len(z), "x, y and z must have the same length"
        v = np.empty((3, npts))
        if not parallel:
            for i in tqdm(range(npts), disable=not show_progress):
                try:
                    vv = self.velocomp(x[i], y[i], z[i])
                except (ZeroDivisionError, ValueError):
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
                    chunksize=chunksize,
                )
                if show_progress:
                    results = tqdm(results, total=npts, desc="velocity array")
                for i, result in enumerate(results):
                    v[:, i] = result

        return v

    def velocity_grid(self, xg, yg, zg, show_progress=True, parallel=False):
        """Compute velocities for an array of points.

        Parameters
        ----------
        xg : 1d-array
            x values of grid
        yg : 1d-array
            y values of grid
        zg : 1d-array
            z values of grid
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
            size (3, len(zg), len(yg), len(xg))
        """
        xg = np.atleast_1d(xg)
        yg = np.atleast_1d(yg)
        zg = np.atleast_1d(zg)
        x, y, z = np.meshgrid(xg, yg, zg)
        v = self.velocity_array(
            x.ravel(),
            y.ravel(),
            z.ravel(),
            show_progress=show_progress,
            parallel=parallel,
        )
        return v.reshape((3, len(yg), len(xg), len(zg))).transpose((0, 3, 1, 2))

    def velocomp(self, x, y, z, aq=None, layer_ltype=None):
        if aq is None:
            aq = self.aq.find_aquifer_data(x, y)
        if (z > aq.z[0]) or z < (aq.z[-1]):
            raise ValueError("z value not inside aquifer")
        if layer_ltype is None:
            layer, ltype, _ = aq.findlayer(z)
        else:
            layer, ltype = layer_ltype
        h = self.head(x, y, aq=aq)
        # qz between aquifer layers
        qzlayer = np.zeros(aq.naq + 1)
        qzlayer[1:-1] = (h[1:] - h[:-1]) / aq.c[1:]
        if aq.ltype[0] == "l":
            qzlayer[0] = (h[0] - aq.hstar) / aq.c[0]
        if ltype == "l":
            vz = qzlayer[layer] / aq.porll[layer]
            vx = 0
            vy = 0
        else:
            qzbot = qzlayer[layer + 1]
            qztop = qzlayer[layer]
            if layer == 0:
                qztop += self.qztop(x, y)
            vz = (
                qzbot + (z - aq.zaqbot[layer]) / aq.Haq[layer] * (qztop - qzbot)
            ) / aq.poraq[layer]
            qx, qy = self.disvec(x, y, aq=aq)
            vx = qx[layer] / (aq.Haq[layer] * aq.poraq[layer])
            vy = qy[layer] / (aq.Haq[layer] * aq.poraq[layer])
        return np.array([vx, vy, vz])

    def solve(self, printmat=0, sendback=0, silent=False):
        """Compute solution."""
        # Initialize elements
        self.initialize()
        # Compute number of equations
        self.neq = np.sum([e.nunknowns for e in self.elementlist])
        if silent is False:
            print(
                "Number of elements, Number of equations:",
                len(self.elementlist),
                ",",
                self.neq,
            )
        if self.neq == 0:
            if silent is False:
                print("No unknowns. Solution complete")
            return
        mat = np.empty((self.neq, self.neq))
        rhs = np.empty(self.neq)
        ieq = 0
        for e in self.elementlist:
            if e.nunknowns > 0:
                (
                    mat[ieq : ieq + e.nunknowns, :],
                    rhs[ieq : ieq + e.nunknowns],
                ) = e.equation()
                ieq += e.nunknowns
            if silent is False:
                print(".", end="", flush=True)
        if printmat:
            return mat, rhs
        sol = np.linalg.solve(mat, rhs)
        icount = 0
        for e in self.elementlist:
            if e.nunknowns > 0:
                e.setparams(sol[icount : icount + e.nunknowns])
                icount += e.nunknowns
        if silent is False:
            print()  # needed cause the dots are printed
            print("solution complete")
        elif (silent == "dot") or (silent == "."):
            print(".", end="", flush=True)
        if sendback:
            return sol
        return

    def solve_mp(self, nproc=4, printmat=0, sendback=0, silent=False):
        """Compute solution, multiprocessing implementation.

        Notes
        -----
        Estimated speedup approximately by factor of number of physical cores (virtual
        cores do not improve calculation time).
        """
        # Initialize elements
        self.initialize()
        # Compute number of equations
        self.neq = np.sum([e.nunknowns for e in self.elementlist])
        if self.neq == 0:
            return
        if silent is False:
            print(
                "Number of elements, Number of equations:",
                len(self.elementlist),
                ",",
                self.neq,
            )
        if self.neq == 0:
            if silent is False:
                print("No unknowns. Solution complete")
            return
        mat = np.empty((self.neq, self.neq))
        rhs = np.empty(self.neq)

        # start multiprocessing
        if nproc is None:
            nproc = (
                mp.cpu_count() - 1
            )  # make no. of processes equal to 1 less than no. of cores
        elif nproc > mp.cpu_count():
            print(
                "Given 'nproc' larger than no. of cores on machine. "
                f"Setting 'nproc' to {mp.cpu_count()}."
            )
            nproc = mp.cpu_count()

        pool = mp.Pool(processes=nproc)
        results = []
        for e in self.elementlist:
            if e.nunknowns > 0:
                results.append(pool.apply_async(e.equation))
            if silent is False:
                print(".", end="", flush=True)

        pool.close()
        pool.join()

        mat = np.empty((self.neq, self.neq))
        rhs = np.zeros(self.neq)

        ieq = 0

        for p in results:
            imat, irhs = p.get()
            mat[ieq : ieq + imat.shape[0], :] = imat
            rhs[ieq : ieq + irhs.shape[0]] = irhs
            ieq += imat.shape[0]

        # end multiprocessing

        if printmat:
            return mat, rhs
        sol = np.linalg.solve(mat, rhs)
        icount = 0
        for e in self.elementlist:
            if e.nunknowns > 0:
                e.setparams(sol[icount : icount + e.nunknowns])
                icount += e.nunknowns
        if silent is False:
            print()  # needed cause the dots are printed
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
        for iaq in self.aq.inhomdict.values():
            aqs[iaq.name] = iaq.summary()
        if aqs:
            return pd.concat(aqs, axis=0)

    def plot(self, *args, **kwargs):
        warnings.warn(
            "The 'ml.plot' method is deprecated. Use 'ml.plots.topview' instead.",
            DeprecationWarning,
            stacklevel=2,
        )
        return self.plots.topview(**kwargs)

    def contour(self, *args, **kwargs):
        warnings.warn(
            "The 'ml.contour' method is deprecated. Use 'ml.plots.contour' instead.",
            DeprecationWarning,
            stacklevel=2,
        )
        return self.plots.contour(*args, **kwargs)

    def vcontour(self, *args, **kwargs):
        warnings.warn(
            "The 'ml.vcontour' method is deprecated. Use 'ml.plots.vcontour' instead.",
            DeprecationWarning,
            stacklevel=2,
        )
        return self.plots.vcontour(*args, **kwargs)

    def tracelines(self, *args, **kwargs):
        warnings.warn(
            "The 'ml.tracelines' method is deprecated. "
            "Use 'ml.plots.tracelines' instead.",
            DeprecationWarning,
            stacklevel=2,
        )
        return self.plots.tracelines(*args, **kwargs)

    def vcontoursf1D(self, *args, **kwargs):
        warnings.warn(
            "The 'ml.vcontoursf1D' method is deprecated. "
            "Use 'ml.plots.vcontour_stream_function' instead.",
            DeprecationWarning,
            stacklevel=2,
        )
        return self.plots.vcontour_stream_function(*args, **kwargs)


@store_input
class ModelMaq(Model):
    """Create a model by specifying a multi-aquifer sequence of aquifer-leaky layer.

    Parameters
    ----------
    kaq : float, array or list
        Hydraulic conductivity of each aquifer from the top down.
        If float, hydraulic conductivity is the same in all aquifers.
    z : array or list
        Elevation of tops and bottoms of the aquifers from the top down.
        Leaky layers may have zero thickness.

        * if topboundary='conf': length is 2 * number of aquifers
        * if topboundary='semi': length is 2 * number of aquifers + 1
          as top of leaky layer on top of systems needs to be specified
    c : float, array or list
        Resistance of leaky layers from the top down.

           * if float, resistance is the same for all leaky layers
           * if topboundary='conf': length is number of aquifers - 1
           * if topboundary='semi': length is number of aquifers
    poraq : float, array or list
        Porosity of all aquifers from the top down.

           * if float, porosity is the same for all aquifers
           * length is number of aquifers
    porll : float, array or list
        Porosity of all leaky layers from the top down.

           * if float, porosity is the same for all leaky layers
           * if topboundary='conf': length is number of aquifers - 1
           * if topboundary='semi': length is number of aquifers
    topboundary : string, 'conf' or 'semi' (default is 'conf')
        Indicates whether the topboundary is confined ('conf') or
        semi-confined ('semi').
    hstar : float or None (default is None)
        Head value above semi-confining top, only read if topboundary='semi'.
    npor : float, array or list, optional
        Deprecated, use `poraq` and `porll` instead. Overrides `poraq` and `porll` if
        provided.

    Examples
    --------
    Build a model::

        ml = ModelMaq(kaq=[10, 20], z=[20, 12, 10, 0], c=1000)

    """

    def __init__(
        self,
        kaq=1,
        z=None,
        c=None,
        poraq=0.3,
        porll=0.3,
        topboundary="conf",
        hstar=None,
        npor=None,
    ):
        if c is None:
            c = []
        if z is None:
            z = [1, 0]
        self.topboundary = topboundary
        kaq, c, poraq, porll, ltype = param_maq(
            kaq, z, c, poraq, porll, topboundary, npor=npor
        )
        super().__init__(
            kaq=kaq, z=z, c=c, poraq=poraq, porll=porll, ltype=ltype, hstar=hstar
        )
        self.name = "ModelMaq"


@store_input
class Model3D(Model):
    """Create a multi-layer model object consisting of stacked aquifer layers.

    The resistance between the layers is computed from the vertical hydraulic
    conductivity of the layers.

    Parameters
    ----------
    kaq : float, array or list
        hydraulic conductivity of each layer from the top down
        if float, hydraulic conductivity is the same in all aquifers
    z : array or list
        elevation of top of system followed by bottoms of all layers
        from the top down
        bottom of layer is automatically equal to top of layer below it
        length is number of aquifer layers + 1
    kzoverkh : float
        vertical anisotropy ratio vertical k divided by horizontal k
        if float, value is the same for all layers
        length is number of layers
    poraq : float, array or list
        porosity of all aquifer layers.
    porll : float, array or list
        porosity of the leaky layers.
    topboundary : string, 'conf' or 'semi' (default is 'conf')
        indicating whether the top is confined ('conf') or
        semi-confined ('semi')
    topres : float
        resistance of top semi-confining layer (read if topboundary='semi')
    topthick: float
        thickness of top semi-confining layer (read if topboundary='semi')
    hstar : float or None (default is None)
        head value above semi-confining top (read if topboundary='semi')
    npor : float, array or list, optional
        Deprecated, use `poraq` and `porll` instead. Overrides `poraq` and `porll` if
        provided.

    Notes
    -----
    For semi-confined aquifers, set top equal to 'semi' and provide:
       - topres: resistance of top
       - tophick: thickness of top
       - hstar: head above top

    Examples
    --------
    Create a 3D model with 10 layers::

        ml = Model3D(kaq=10, z=np.arange(20, -1, -2), kzoverkh=0.1)

    """

    def __init__(
        self,
        kaq=1,
        z=None,
        kzoverkh=1,
        poraq=0.3,
        porll=0.3,
        topboundary="conf",
        topres=0,
        topthick=0,
        hstar=0,
        npor=None,
    ):
        """Model3D.

        for semi-confined aquifers, set top equal to 'semi' and provide
        topres: resistance of top
        tophick: thickness of top
        hstar: head above top.
        """
        if z is None:
            z = [1, 0]
        kaq, kzoverkh, c, poraq, porll, ltype = param_3d(
            kaq, z, kzoverkh, poraq, porll, topboundary, topres, npor=npor
        )
        if topboundary.startswith("sem"):
            z = np.hstack((z[0] + topthick, z))
        model3d = True
        super().__init__(
            kaq=kaq,
            z=z,
            c=c,
            poraq=poraq,
            porll=porll,
            ltype=ltype,
            model3d=model3d,
            hstar=hstar,
        )
        self.aq.kzoverkh = kzoverkh  # add kzoverkh to aquifer object
        self.name = "Model3D"


@store_input
class ModelXsection(Model):
    r"""Model for cross-section (2D vertical slice) problems.

    A cross-section model represents flow in a vertical plane, typically used
    for analyzing flow patterns in aquifers along a transect.

    Parameters
    ----------
    naq : int, optional
        Number of aquifers in the model, by default 1. Each Xsection added
        to this model must have the same number of aquifers.

    Notes
    -----
    A `ModelXsection` may consist of an arbitrary number of `Xsection3D` or
    `XsectionMaq` sections. The combined domain of all sections must span from $x =
    -\infty$ to $x = +\infty$, with no gaps.
    """

    def __init__(self, naq=1):
        self.naq = naq
        self.elementlist = []
        self.elementdict = {}  # only elements that have a label
        self.aq = SimpleAquifer(self, naq)

        self.plots = PlotSteadyXsection(self)
        self.name = "ModelXsection"
        self.model_type = "steady"

        self.initialized = False

    def check_inhoms(self):
        """Check inhoms.

        Checks that the number of aquifers in each inhomogeneity matches the number of
        aquifers in the model, and whether the inhoms span from -inf to inf.
        """
        # check aquifers
        if not self.aq.inhomdict:
            return
        naqs = {}
        for inhom in self.aq.inhomdict.values():
            naqs[inhom.name] = inhom.naq
        check = np.array(list(naqs.values())) == self.aq.naq
        if not check.all():
            raise ValueError(f"Number of aquifers does not match {self.aq.naq}:\n{naqs}")
        # check -inf to inf
        x1list = np.array([inhom.x1 for inhom in self.aq.inhomdict.values()])
        x2list = np.array([inhom.x2 for inhom in self.aq.inhomdict.values()])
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

    def initialize(self):
        self.check_inhoms()
        super().initialize()
