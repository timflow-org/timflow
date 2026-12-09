"""Base plotting functionality for timflow models.

Provides shared plotting methods that are inherited by both steady-state
and transient model plotting classes.
"""

from typing import Literal, Optional

import matplotlib.pyplot as plt
import numpy as np

plt.rcParams["contour.negative_linestyle"] = "solid"

__all__ = ["PlotBase", "PlotBaseXsection"]


def _unsupported(func):
    """Mark a plotting method as unsupported (it raises NotImplementedError).

    Marked methods are excluded from the method list in ``__repr__``.
    """
    func._unsupported = True
    return func


class PlotBase:
    """Base class for plotting functionality in timflow models.

    This class contains shared plotting methods that are used by both steady-state
    (timflow.steady) and transient (timflow.transient) models. Model-specific plotting
    classes should inherit from this base class.

    Attributes
    ----------
    _ml : Model
        Reference to the model instance
    """

    def __init__(self, ml):
        """Initialize the base plotting class.

        Parameters
        ----------
        ml : Model
            The model instance to plot
        """
        self._ml = ml

    def _public_methods(self):
        """Return names of supported public methods (used by ``__repr__``).

        Methods marked with the :func:`_unsupported` decorator are excluded.
        """
        methods = []
        for name in dir(self):
            if name.startswith("_"):
                continue
            if getattr(getattr(self, name, None), "_unsupported", False):
                continue
            methods.append(name)
        return methods

    def __repr__(self):
        """Return string representation of Plots submodule."""
        methods = "".join([f"\n - {meth}" for meth in self._public_methods()])
        model_type = getattr(self._ml, "model_type", "unknown")
        return f"timflow {model_type} plots, available methods:" + methods

    def topview(self, win=None, ax=None, figsize=None, layers=None):
        """Plot top-view.

        This method plots all elements (in specified layers).

        Parameters
        ----------
        win : list or tuple
            [x1, x2, y1, y2]
        ax : matplotlib.Axes, optional
            axes to plot on, default is None which creates a new figure
        figsize : tuple of 2 values
            size of figure
        layers : int or list of ints, optional
            layers to plot, default is None which plots elements in all layers

        Returns
        -------
        ax : matplotlib.Axes
            axes with plot
        """
        if ax is None:
            _, ax = plt.subplots(figsize=figsize)
            ax.set_aspect("equal", adjustable="box")
        if layers is not None and isinstance(layers, int):
            layers = [layers]
        for e in self._ml.elementlist:
            if layers is None:
                e.plot(ax=ax, layer=layers)
            elif (
                isinstance(e.layers, (list, tuple))
                and e.layers
                and isinstance(e.layers[0], (list, tuple, np.ndarray))
            ):
                if any(np.isin(child_layers, layers).any() for child_layers in e.layers):
                    e.plot(ax=ax, layer=layers)
            elif np.isin(e.layers, layers).any():
                e.plot(ax=ax, layer=layers)
        if win is not None:
            ax.axis(win)
        return ax

    def _xsection(
        self,
        xy: Optional[list[tuple[float]]] = None,
        labels: bool = True,
        params: bool = False,
        names: bool = False,
        ax=None,
        fmt: str | None = None,
        units: dict | None = None,
        layer_names: tuple | dict = ("aquifer", "leaky layer"),
        hstar: float | None = None,
        boundaries: bool = True,
        horizontal_axis: Literal["x", "y", "s"] = "s",
        sep: Literal[", ", "\n"] = ", ",
        ha: str = "center",
        **kwargs,
    ):
        r"""Plot cross-section of model.

        This is a shared method that handles cross-section plotting for both
        steady and transient models. The method automatically adapts the parameter
        labels based on the model type.

        Parameters
        ----------
        xy : list of tuples, optional
            list of tuples with coordinates of the form [(x0, y0), (x1, y1)]. If not
            provided, a cross section with length 1 is plotted for 3D models.
            For cross-section models the left and right are derived from the elements.
        labels : bool, optional
            add layer numbering labels to plot
        params : bool, optional
            add parameter values to plot
        names : bool, optional
            add inhomogeneity names to plot, only supported for cross-section models.
        ax : matplotlib.Axes, optional
            axes to plot on, default is None which creates a new figure
        fmt : str, optional
            format string for parameter values, e.g. '.2f' for 2 decimals
        units : dict, optional
            dictionary with units keyed by timflow parameter names,
            e.g. {'kaq': 'm/d', 'c': 'd', 'Saq': 'm$^{-1}$', 'Sll': 'm$^{-1}$'}
        layer_names : 2-tuple or dict
            words to use for aquifers and leaky layers, default is
            ('aquifer', 'leaky layer').
            If a dict is provided, it maps layer type and number to a name,
            e.g. {'aquifer 0': 'top aquifer', 'leaky layer 1': 'clay layer'}
        horizontal_axis : str
            's' for distance along cross-section on x-axis (default)
            'x' for using x-coordinates on x-axis
            'y' for using y-coordinates on x-axis
        hstar : float, optional
            override hstar value for plotting water level in transient
            1D inhomogeneities that use hstar, useful for plotting pretty
            cross-sections when reference level is not equal to 0.
        boundaries : bool, optional
            whether to plot aquifer boundaries for cross-section models,
            default is True
        sep : str
            Separator between parameters, either ", " or "\n"
        ha : str, optional
            Horizontal alignment for parameter labels. Defaults to "center".
        **kwargs
            passed on to all ax.plot calls

        Returns
        -------
        ax : matplotlib.Axes
            axes with plot
        """
        # check if model is initialized
        # if not self._ml.initialized:
        #     raise ValueError(
        #         "Model is not initialized. Call `ml.initialize()` or `ml.solve()`"
        #         " before plotting."
        #     )
        if ax is None:
            _, ax = plt.subplots(1, 1, figsize=(8, 4))

        # Check if SimpleAquifer, import here to avoid circular imports
        from timflow.steady.aquifer import SimpleAquifer as SteadySimpleAquifer
        from timflow.transient.aquifer import SimpleAquifer as TransientSimpleAquifer

        if isinstance(self._ml.aq, (SteadySimpleAquifer, TransientSimpleAquifer)):
            return self._xsection_simple_aquifer(
                xy=xy,
                labels=labels,
                params=params,
                names=names,
                ax=ax,
                fmt=fmt,
                units=units,
                layer_names=layer_names,
                hstar=hstar,
                boundaries=boundaries,
                sep=sep,
                ha=ha,
            )

        # Standard cross-section for multi-layer models
        if fmt is None:
            fmt = ""

        # Get cross-section line parameters
        r0, r, _, _, _, _ = self._get_xsection_line_params(xy, ax, horizontal_axis)

        # Get layer and aquifer numbering indices
        lli, aqi = self._get_layer_indices()

        # Plot layers
        self._xection_plot_layers(
            r0,
            r,
            labels,
            params,
            fmt,
            units,
            layer_names,
            lli,
            aqi,
            ax,
            sep=sep,
            ha=ha,
            **kwargs,
        )

        # Plot aquifer-aquifer boundaries
        self._xsection_aquifer_boundaries(ax, **kwargs)

        # Add top and bottom lines
        ax.axhline(self._ml.aq.z[0], color="k", lw=0.75, **kwargs)
        ax.axhline(self._ml.aq.z[-1], color="k", lw=3.0, **kwargs)

        # Set ylabel
        ax.set_ylabel("elevation")

        # Remove x-ticks if no coordinates provided
        if xy is None:
            ax.xaxis.set_ticks([])
            ax.xaxis.set_ticklabels([])

        return ax

    def xsection(
        self,
        xy: Optional[list[tuple[float]]] = None,
        labels: bool = True,
        params: bool = False,
        names: bool = False,
        ax=None,
        fmt: str | None = None,
        units: dict | None = None,
        layer_names: tuple | dict = ("aquifer", "leaky layer"),
        hstar: float | None = None,
        boundaries: bool = True,
        horizontal_axis: Literal["x", "y", "s"] = "s",
        sep: Literal[", ", "\n"] = ", ",
        ha: str = "center",
        **kwargs,
    ):
        r"""Plot cross-section of model.

        This is a shared method that handles cross-section plotting for both
        steady and transient models. The method automatically adapts the parameter
        labels based on the model type.

        Parameters
        ----------
        xy : list of tuples, optional
            list of tuples with coordinates of the form [(x0, y0), (x1, y1)]. If not
            provided, a cross section with length 1 is plotted for 3D models.
            For cross-section models the left and right are derived from the elements.
        labels : bool, optional
            add layer numbering labels to plot
        params : bool, optional
            add parameter values to plot
        names : bool, optional
            add inhomogeneity names to plot, only supported for cross-section models.
        ax : matplotlib.Axes, optional
            axes to plot on, default is None which creates a new figure
        fmt : str, optional
            format string for parameter values, e.g. '.2f' for 2 decimals
        units : dict, optional
            dictionary with units keyed by timflow parameter names,
            e.g. {'kaq': 'm/d', 'c': 'd', 'Saq': 'm$^{-1}$', 'Sll': 'm$^{-1}$'}
        layer_names : 2-tuple or dict
            words to use for aquifers and leaky layers, default is
            ('aquifer', 'leaky layer').
            If a dict is provided, it maps layer type and number to a name,
            e.g. {'aquifer 0': 'top aquifer', 'leaky layer 1': 'clay layer'}
        horizontal_axis : str
            's' for distance along cross-section on x-axis (default)
            'x' for using x-coordinates on x-axis
            'y' for using y-coordinates on x-axis
        hstar : float, optional
            override hstar value for plotting water level in transient
            1D inhomogeneities that use hstar, useful for plotting pretty
            cross-sections when reference level is not equal to 0.
        boundaries : bool, optional
            whether to plot aquifer boundaries for cross-section models,
            default is True
        sep : str
            Separator between parameters, either ", " or "\n"
        ha : str, optional
            Horizontal alignment for parameter labels. Defaults to "center".
        **kwargs
            passed on to all ax.plot calls

        Returns
        -------
        ax : matplotlib.Axes
            axes with plot
        """
        return self._xsection(
            xy=xy,
            labels=labels,
            params=params,
            names=names,
            ax=ax,
            fmt=fmt,
            units=units,
            layer_names=layer_names,
            hstar=hstar,
            boundaries=boundaries,
            horizontal_axis=horizontal_axis,
            sep=sep,
            ha=ha,
            **kwargs,
        )

    def topview_and_xsection(
        self,
        win=None,
        axes=None,
        figsize=None,
        topfigfrac=0.8,
        layers=None,
        horizontal_axis: Literal["x", "y"] = "x",
        **xsection_kwargs,
    ):
        """Plot top-view above and cross-section below.

        This method plots the top-view and cross-section side by side
        in a single figure.

        Parameters
        ----------
        win : list or tuple
            [x1, x2, y1, y2]
        axes : list of matplotlib.Axes, optional
            axes to plot on, default is None which creates a new figure
        figsize : tuple of 2 values
            size of figure
        topfigfrac : float
            fraction of figure width for top-view plot
        layers : int or list of ints, optional
            layers to plot, default is None which plots elements in all layers
        horizontal_axis : str
            'x' for using x-coordinates on x-axis
            'y' for using y-coordinates on x-axis
        **xsection_kwargs : dict
            additional keyword arguments passed to xsection()

        Returns
        -------
        axes : list of matplotlib.Axes
            axes with plots [topview_ax, xsection_ax]
        """
        if axes is None:
            _, axes = plt.subplots(
                2,
                1,
                figsize=figsize,
                gridspec_kw={"height_ratios": [topfigfrac, 1 - topfigfrac]},
                sharex=True if horizontal_axis == "x" else False,
            )

            axes[0].set_aspect("equal", adjustable="box")
        self.topview(win=win, ax=axes[0], layers=layers)
        # Match bottom axes width to top axes after aspect adjustments
        top_pos = axes[0].get_position()
        bottom_pos = axes[1].get_position()
        axes[1].set_position(
            [top_pos.x0, bottom_pos.y0, top_pos.width, bottom_pos.height]
        )
        if win is None:
            win = axes[0].axis()  # Get limits from topview
        if horizontal_axis == "x":
            # along x, at the middle of y-range
            xy = [(win[0], np.mean(win[2:])), (win[1], np.mean(win[2:]))]
        elif horizontal_axis == "y":
            # along x, at the middle of y-range
            xy = [(np.mean(win[:2]), win[2]), (np.mean(win[:2]), win[3])]
        else:
            raise ValueError("horizontal_axis must be 'x' or 'y'.")
        self._xsection(
            xy=xy,
            ax=axes[1],
            horizontal_axis=horizontal_axis,
            labels=xsection_kwargs.pop("labels", False),
            **xsection_kwargs,
        )
        return axes

    def _xsection_simple_aquifer(
        self,
        xy,
        labels,
        params,
        names,
        ax,
        fmt,
        units=None,
        layer_names=("aquifer", "leaky layer"),
        hstar=None,
        boundaries=True,
        sep: Literal[", ", "\n"] = ", ",
        ha: str = "center",
    ):
        """Handle cross-section plotting for SimpleAquifer models."""
        # Default implementation - can be overridden
        # Plot elements

        x_min = np.inf
        x_max = -np.inf
        for e in self._ml.elementlist:
            x_min = min(
                [
                    getattr(e, "xls", np.inf),
                    getattr(e, "xld", np.inf),
                    x_min,
                ]
            )
            x_max = max(
                [
                    getattr(e, "xls", -np.inf),
                    getattr(e, "xld", -np.inf),
                    x_max,
                ]
            )

        if xy is not None:
            (x1, _), (x2, _) = xy
        else:
            dx = x_max - x_min
            if np.isinf(dx) or dx == 0.0:
                x1 = -np.inf
                x2 = np.inf
            else:
                x1 = x_min - 0.25 * dx
                x2 = x_max + 0.25 * dx

        # Plot inhoms (implementation differs between steady/transient)
        self._xsection_plot_inhoms(
            ax=ax,
            labels=labels,
            params=params,
            names=names,
            x1=x1,
            x2=x2,
            fmt=fmt,
            units=units,
            layer_names=layer_names,
            sep=sep,
            ha=ha,
        )
        if not np.isinf(x1) and not np.isinf(x2):
            ax.set_xlim(x1, x2)
        ax.set_ylabel("elevation")
        ax.set_xlabel("x")

        # import here to avoid circular imports
        from timflow.transient.stripareasink import HstarXsection

        for e in self._ml.elementlist:
            if isinstance(e, HstarXsection):
                if isinstance(hstar, dict):
                    hs = hstar.get(e.name, "first")
                else:
                    hs = hstar
                e.plot(ax=ax, hstar=hs)
            else:
                if not e.inhomelement or boundaries:
                    e.plot(ax=ax)

        return ax

    def _xsection_plot_inhoms(
        self,
        ax,
        labels,
        params,
        names,
        x1,
        x2,
        fmt,
        units,
        layer_names,
        sep: Literal[", ", "\n"] = ", ",
        ha: str = "center",
    ):
        r"""Plot inhomogeneities for SimpleAquifer models.

        Parameters
        ----------
        ax : matplotlib.Axes
            Axes to plot on
        labels : bool
            Whether to add labels
        params : bool
            Whether to add parameter values
        names : bool
            Whether to add inhomogeneity names
        x1, x2 : float
            Extent of the plot
        fmt : str
            Format string for parameter values
        units : dict or None
            Dictionary of units keyed by timflow parameter names
            e.g. {'kaq': 'm/d', 'c': 'd', 'Saq': 'm$^{-1}$', 'Sll': 'm$^{-1}$'}.
        layer_names : 2-tuple or dict
            words to use for aquifers and leaky layers, default is
            ('aquifer', 'leaky layer').
            If a dict is provided, it maps layer type and number to a name,
            e.g. {'aquifer 0': 'top aquifer', 'leaky layer 1': 'clay layer'
        sep : str, optional
            Separator between parameters, either ", " or "\n"
        ha : str, optional
            Horizontal alignment for parameter labels. Defaults to "center".
        """
        if len(self._ml.aq.inhomdict) == 0:
            raise ValueError(
                "No inhomogeneities found in ModelXsection, nothing to plot."
            )
        for inhom in self._ml.aq.inhomdict.values():
            inhom.plot(
                ax=ax,
                labels=labels,
                params=params,
                names=names,
                x1=x1,
                x2=x2,
                fmt=fmt,
                units=units,
                layer_names=layer_names,
                sep=sep,
                ha=ha,
            )

    def _get_xsection_line_params(self, xy, ax, horizontal_axis):
        """Get parameters for cross-section line.

        Parameters
        ----------
        xy : list of tuples or None
            Coordinates defining the cross-section
        ax : matplotlib.Axes
            Axes to plot on
        horizontal_axis : str
            Which axis to use for horizontal ('x', 'y', or 's')

        Returns
        -------
        r0 : float
            Starting position for horizontal axis
        r : float
            Length of cross-section
        x0, y0, x1, y1 : float
            Coordinates of start and end points
        """
        if xy is not None:
            (x0, y0), (x1, y1) = xy
            r = np.sqrt((x1 - x0) ** 2 + (y1 - y0) ** 2)
            if horizontal_axis == "s":
                ax.set_xlim(0, r)
                r0 = 0.0
            elif horizontal_axis == "x":
                ax.set_xlim(np.min([x0, x1]), np.max([x0, x1]))
                r0 = np.min([x0, x1])
            elif horizontal_axis == "y":
                ax.set_xlim(np.min([y0, y1]), np.max([y0, y1]))
                r0 = np.min([y0, y1])
            else:
                raise ValueError("horizontal_axis must be 'x', 'y', or 's'")
        else:
            r0 = 0.0
            r = 1.0
            x0, y0, x1, y1 = 0.0, 0.0, 1.0, 0.0
            ax.set_xticks([])

        return r0, r, x0, y0, x1, y1

    def _get_layer_indices(self):
        """Get starting indices for layer and aquifer numbering.

        Returns
        -------
        lli : int or None
            Starting index for leaky layers
        aqi : int or None
            Starting index for aquifers
        """
        lli = 1 if self._ml.aq.ltype[0] == "a" else 0
        aqi = 0
        return lli, aqi

    def _xection_plot_layers(
        self,
        r0,
        r,
        labels,
        params,
        fmt,
        units,
        layer_names,
        lli,
        aqi,
        ax,
        sep: Literal[", ", "\n"] = ", ",
        ha: str = "center",
        **kwargs,
    ):
        r"""Plot individual layers in the cross-section.

        Parameters
        ----------
        r0 : float
            Starting position for horizontal axis
        r : float
            Length of cross-section
        labels : bool
            Whether to add layer labels
        params : bool
            Whether to add parameter values
        fmt : str
            Format string for parameter values
        layer_names : 2-tuple or dict
            words to use for aquifer and leaky layer, default is
            ('aquifer', 'leaky layer').
            If a dict is provided, it maps layer type and number to a name,
            e.g. {'aquifer 0': 'top aquifer', 'leaky layer 1': 'clay layer'}
        units : dict or None
            Dictionary of units keyed by timflow parameter names
            e.g. {'kaq': 'm/d', 'c': 'd', 'Saq': 'm$^{-1}$', 'Sll': 'm$^{-1}$'}
        lli : int or None
            Current leaky layer index
        aqi : int or None
            Current aquifer index
        ax : matplotlib.Axes
            Axes to plot on
        sep : str
            Separator between parameters, either ", " or "\n"
        ha : str, optional
            Horizontal alignment for parameter labels. Defaults to "center".
        **kwargs
            passed on to all ax.plot calls
        """
        for i in range(self._ml.aq.nlayers):
            if i > 0 and self._ml.aq.ltype[i] == self._ml.aq.ltype[i - 1]:
                lli += 1
            # Plot leaky layers
            if self._ml.aq.ltype[i] == "l":
                ax.axhspan(
                    ymin=self._ml.aq.z[i + 1],
                    ymax=self._ml.aq.z[i],
                    color=[0.8, 0.8, 0.8],
                    **kwargs,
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
                        np.mean(self._ml.aq.z[i : i + 2]),
                        llname,
                        ha="center",
                        va="center",
                    )
                if params:
                    self._xsection_leaky_layer_params(
                        ax, r0, r, labels, fmt, units, lli, i, sep=sep, ha=ha
                    )

                lli += 1

            # Plot aquifers
            if self._ml.aq.ltype[i] == "a":
                if labels:
                    if isinstance(layer_names, tuple):
                        aqname = f"{layer_names[0]} {aqi}"
                    elif isinstance(layer_names, dict):
                        aqname = f"aquifer {aqi}"
                        aqname = layer_names.get(aqname, aqname)
                    else:
                        aqname = f"aquifer {aqi}"
                    ax.text(
                        r0 + 0.5 * r if not params else r0 + 0.25 * r,
                        np.mean(self._ml.aq.z[i : i + 2]),
                        aqname,
                        ha="center",
                        va="center",
                        **kwargs,
                    )
                if params:
                    self._xsection_aquifer_params(
                        ax, r0, r, labels, fmt, units, aqi, i, sep=sep, ha=ha
                    )

                aqi += 1

    def _xsection_leaky_layer_params(
        self,
        ax,
        r0,
        r,
        labels,
        fmt,
        units,
        lli,
        layer_idx,
        sep: Literal[", ", "\n"] = ", ",
        ha: str = "center",
    ):
        r"""Add parameter text for leaky layers.

        Parameters
        ----------
        ax : matplotlib.Axes
            Axes to plot on
        r0 : float
            Starting position for horizontal axis
        r : float
            Length of cross-section
        labels : bool
            Whether labels are being plotted
        fmt : str
            Format string for parameter values
        units : dict or None
            Dictionary of units keyed by timflow parameter names
            e.g. {'kaq': 'm/d', 'c': 'd', 'Saq': 'm$^{-1}$', 'Sll': 'm$^{-1}$'}
        lli : int
            Leaky layer index
        layer_idx : int
            Layer index in the model
        sep : str
            Separator between parameters, either ", " or "\n"
        ha : str, optional
            Horizontal alignment for parameter labels. Defaults to "center".
        """
        if self._ml.model_type == "steady":
            # Steady state: only resistance c
            if units is not None:
                unitstr = f" {units['c']}" if "c" in units else ""
            else:
                unitstr = ""
            paramtxt = f"$c$ = {self._ml.aq.c[lli]:{fmt}}" + unitstr
        else:
            # Transient: resistance c and storage Sll
            ssfmt = ".2e"
            cstr = f"$c$ = {self._ml.aq.c[lli]:{fmt}}"
            Slli = self._ml.aq.Sll[lli]
            if Slli > 1e-20:
                sstr = f"$S_s$ = {Slli:{ssfmt}}"
            else:
                sstr = "$S_s$ = 0.0"
            if units is not None:
                c_unitstr = f" {units['c']}" if "c" in units else ""
                # Prefer Sll unit; fall back to Saq for compatibility.
                ss_unitstr = f" {units['Sll']}" if "Sll" in units else ""
            else:
                c_unitstr = ""
                ss_unitstr = ""
            paramtxt = cstr + c_unitstr + sep + sstr + ss_unitstr
            if hasattr(self._ml.aq, "leffll") and self._ml.aq.leffll[lli] != 0:
                paramtxt += f"{sep}$\\beta$ = {self._ml.aq.leffll[lli]:{fmt}}"

        ax.text(
            r0 + 0.75 * r if labels else r0 + 0.5 * r,
            np.mean(self._ml.aq.z[layer_idx : layer_idx + 2]),
            paramtxt,
            ha=ha,
            va="center",
        )

    def _xsection_aquifer_params(
        self,
        ax,
        r0,
        r,
        labels,
        fmt,
        units,
        aqi,
        layer_idx,
        sep: Literal[", ", "\n"] = ", ",
        ha: str = "center",
    ):
        r"""Add parameter text for aquifers.

        Parameters
        ----------
        ax : matplotlib.Axes
            Axes to plot on
        r0 : float
            Starting position for horizontal axis
        r : float
            Length of cross-section
        labels : bool
            Whether labels are being plotted
        fmt : str
            Format string for parameter values
        units : dict or None
            Dictionary of units keyed by timflow parameter names
            e.g.{'kaq': 'm/d', 'c': 'd', 'Saq': 'm$^{-1}$', 'Sll': 'm$^{-1}$'}
        aqi : int
            Aquifer index
        layer_idx : int
            Layer index in the model
        sep : str
            Separator between parameters, either ", " or "\n"
        ha : str, optional
            Horizontal alignment for parameter labels. Defaults to "center".
        """
        # Steady state: only hydraulic conductivity
        if units is not None:
            kh_unitstr = f" {units['kaq']}" if "kaq" in units else ""
            ss_unitstr = f" {units['Saq']}" if "Saq" in units else ""
        else:
            kh_unitstr = ""
            ss_unitstr = ""
        paramtxt = f"$k_h$ = {self._ml.aq.kaq[aqi]:{fmt}}" + kh_unitstr

        # Model3D adds vertical anisotropy
        if self._ml.name == "Model3D":
            paramtxt += f"{sep}$k_z/k_h$ = {self._ml.aq.kzoverkh[aqi]:{fmt}}"

        # Transient: add (specific) storage
        if self._ml.model_type == "transient":
            # Transient: hydraulic conductivity and storage
            ssfmt = ".2e"
            if aqi == 0 and self._ml.aq.phreatictop:
                # Top phreatic aquifer uses S instead of Ss
                paramtxt += f"{sep}$S$ = {self._ml.aq.Saq[aqi]:{fmt}}"
            else:
                paramtxt += f"{sep}$S_s$ = {self._ml.aq.Saq[aqi]:{ssfmt}}" + ss_unitstr
            if hasattr(self._ml.aq, "leffaq") and self._ml.aq.leffaq[aqi] != 0:
                paramtxt += f"{sep}$\\beta$ = {self._ml.aq.leffaq[aqi]:{fmt}}"

        ax.text(
            r0 + 0.75 * r if labels else r0 + 0.5 * r,
            np.mean(self._ml.aq.z[layer_idx : layer_idx + 2]),
            paramtxt,
            ha=ha,
            va="center",
        )

    def _xsection_aquifer_boundaries(self, ax, **kwargs):
        """Plot boundaries between aquifer-aquifer interfaces.

        Parameters
        ----------
        ax : matplotlib.Axes
            Axes to plot on
        """
        for i in range(1, self._ml.aq.nlayers):
            if self._ml.aq.ltype[i] == "a" and self._ml.aq.ltype[i - 1] == "a":
                ax.axhspan(
                    ymin=self._ml.aq.z[i],
                    ymax=self._ml.aq.z[i],
                    color=[0.8, 0.8, 0.8],
                    **kwargs,
                )

    def contour(self, **kwargs):
        """Create head contour plot.

        This method should be implemented by subclasses to provide
        model-specific contour calls.

        Raises
        ------
        NotImplementedError
            If not implemented in subclass
        """
        raise NotImplementedError("contour() must be implemented in subclass")

    @staticmethod
    def _get_xy_arrays(win, ngr, nudge=0.0):
        """Helper to create x and y arrays for contouring.

        Parameters
        ----------
        win : list or tuple
            [x1, x2, y1, y2]
        ngr : scalar, tuple or list
            if scalar: number of grid points in x and y direction
            if tuple or list: nx, ny, number of grid points in x and y
            directions
        nudge : float
            small value to nudge grid points away from boundaries, default is 0

        Returns
        -------
        xg, yg : 1D arrays
            x and y coordinates of grid points for contouring
        """
        x1, x2, y1, y2 = win
        if np.isscalar(ngr):
            nx = ny = ngr
        else:
            nx, ny = ngr
        xg = np.linspace(x1 + nudge, x2 - nudge, nx)
        yg = np.linspace(y1 + nudge, y2 - nudge, ny)
        return xg, yg

    def contour_array(
        self,
        x,
        y,
        arr,
        layers=0,
        levels=20,
        color=None,
        cmap=None,
        figsize=None,
        ax=None,
        labels=True,
        decimals=0,
        legend=True,
        layout=True,
        return_contours=False,
        **kwargs,
    ):
        """Contour array in plan view.

        Parameters
        ----------
        x, y : 1D arrays
            coordinates of grid points
        arr : 2D or 3D array
            array to contour; if 3D, the first dimension corresponds to layers
        layers : integer or array (default 0)
            layers that are contoured
        levels : integer or array (default 20)
            levels that are contoured
        color : str or list of strings
            color of contour lines
        cmap : str or matplotlib colormap
            colormap for contour lines, only used if color is None
        figsize : tuple of 2 values (default is mpl default)
            size of figure
        ax : matplotlib.Axes
            axes to plot on, default is None which creates a new figure
        labels : boolean (default True)
            print labels along contours
        decimals : integer (default 0)
            number of decimals of labels along contours
        legend : list or boolean (default True)
            add legend to figure; if list of strings, use strings as names
        layout : boolean (default True)
            plot layout of elements
        return_contours : bool
            if True, return contour sets, default is False
        **kwargs
            additional keyword arguments passed to ax.contour()

        Returns
        -------
        ax : matplotlib.Axes
            axes with plot
        """
        return self._contour_array(
            x=x,
            y=y,
            arr=arr,
            layers=layers,
            levels=levels,
            color=color,
            cmap=cmap,
            figsize=figsize,
            ax=ax,
            labels=labels,
            decimals=decimals,
            legend=legend,
            layout=layout,
            return_contours=return_contours,
            **kwargs,
        )

    def _contour_array(
        self,
        x,
        y,
        arr,
        layers=0,
        levels=20,
        color=None,
        cmap=None,
        figsize=None,
        ax=None,
        labels=True,
        decimals=0,
        legend=True,
        layout=True,
        return_contours=False,
        **kwargs,
    ):
        """Implementation of contour_array(); internal calls should use this."""
        layers = np.atleast_1d(layers)
        if ax is None:
            _, ax = plt.subplots(figsize=figsize)
            ax.set_aspect("equal", adjustable="box")
        # color
        per_level_colors = False
        if color is None and cmap is None:
            c = plt.rcParams["axes.prop_cycle"].by_key()["color"]
        elif isinstance(color, str):
            c = len(layers) * [color]
        elif isinstance(color, list):
            c = color
            if len(c) > 0 and not isinstance(c[0], str):
                per_level_colors = True  # list of RGBA tuples, one per contour level
        else:
            c = None

        # contour
        cslist = []
        cshandlelist = []
        for i in range(len(layers)):
            if color is None and cmap is not None:
                _colors = None
            else:
                _colors = c if per_level_colors else c[i]
            iarr = arr[i] if arr.ndim == 3 else arr
            cs = ax.contour(x, y, iarr, levels, colors=_colors, cmap=cmap, **kwargs)
            cslist.append(cs)
            handles, _ = cs.legend_elements()
            cshandlelist.append(handles[0])
            if labels:
                fmt = "%1." + str(decimals) + "f"
                ax.clabel(cs, fmt=fmt)
        if isinstance(legend, list):
            ax.legend(cshandlelist, legend, loc=(0, 1), frameon=False, ncol=3)
        elif legend:
            legendlist = ["layer " + str(i) for i in layers]
            ax.legend(cshandlelist, legendlist, loc=(0, 1), frameon=False, ncol=3)
        if layout:
            self.topview(win=[x.min(), x.max(), y.min(), y.max()], layers=layers, ax=ax)
        if return_contours:
            return ax, cslist
        return ax

    def vcontour_array(
        self,
        x,
        y,
        arr,
        levels=20,
        labels=True,
        decimals=0,
        color=None,
        cmap=None,
        vinterp=True,
        ax=None,
        figsize=None,
        layout=True,
        horizontal_axis: Literal["x", "y", "s"] = "s",
        return_contours=False,
        **kwargs,
    ):
        """Contour array in vertical cross-section.

        This method derives the vertical coordinates based on the model layers.
        It assumes that the input array has shape (layers, len(x)). Use vinterp
        to control whether to interpolate between layer centers or use constant
        values within each layer.

        Parameters
        ----------
        x : 1D array
            horizontal coordinates of grid points
        y : 1D array
            horizontal coordinates of grid points
        arr : 2D array
            array to contour, shape (naq, len(x))
        levels : integer or array (default 20)
            levels that are contoured
        labels : boolean (default True)
            print labels along contours
        decimals : integer (default 0)
            number of decimals of labels along contours
        color : str or list of strings
            color of contour lines
        cmap : str or matplotlib colormap
            colormap for contour lines, only used if color is None
        vinterp : boolean
            when True, interpolate between centers of layers
            when False, constant value vertically in each layer
        ax : matplotlib.Axes
            axes to plot on, default is None which creates a new figure
        figsize : tuple of 2 values (default is mpl default)
            size of figure
        layout : boolean
            plot layout if True
        horizontal_axis : str, optional
            's' for distance along cross-section on x-axis (default)
            'x' for using x-coordinates on x-axis
            'y' for using y-coordinates on x-axis
        return_contours : bool
            if True, return contour set, default is False
        **kwargs
            additional keyword arguments passed to ax.contour()

        Returns
        -------
        cs : contour set
        """
        return self._vcontour_array(
            x=x,
            y=y,
            arr=arr,
            levels=levels,
            labels=labels,
            decimals=decimals,
            color=color,
            cmap=cmap,
            vinterp=vinterp,
            ax=ax,
            figsize=figsize,
            layout=layout,
            horizontal_axis=horizontal_axis,
            return_contours=return_contours,
            **kwargs,
        )

    def _vcontour_array(
        self,
        x,
        y,
        arr,
        levels=20,
        labels=True,
        decimals=0,
        color=None,
        cmap=None,
        vinterp=True,
        ax=None,
        figsize=None,
        layout=True,
        horizontal_axis: Literal["x", "y", "s"] = "s",
        return_contours=False,
        **kwargs,
    ):
        """Implementation of vcontour_array(); internal calls should use this."""
        if horizontal_axis == "x":
            x = x
        elif horizontal_axis == "y":
            x = y
        elif horizontal_axis == "s":
            x = np.sqrt((x - x[0]) ** 2 + (y - y[0]) ** 2)
        else:
            raise ValueError("horizontal_axis must be 'x', 'y', or 's'")
        # find aquifer for z coordinates
        if self._ml.name == "ModelXsection":
            aq = self._ml.aq.find_aquifer_data(x[0], y[0])  # use aquifer at first coord
        else:
            aq = self._ml.aq
        if vinterp:
            z = 0.5 * (aq.zaqbot + aq.zaqtop)
            z = np.hstack((aq.zaqtop[0], z, aq.zaqbot[-1]))
            arr = np.vstack((arr[0], arr, arr[-1]))
        else:
            z = np.empty(2 * aq.naq)
            for i in range(aq.naq):
                z[2 * i] = aq.zaqtop[i]
                z[2 * i + 1] = aq.zaqbot[i]
            arr = np.repeat(arr, 2, 0)
        if ax is None:
            _, ax = plt.subplots(figsize=figsize)
        if layout:
            self._xsection(
                xy=[(x[0], y[0]), (x[-1], y[-1])],
                labels=False,
                ax=ax,
                horizontal_axis=horizontal_axis,
            )
        if color is not None and cmap is not None:
            cmap = None
        cs = ax.contour(x, z, arr, levels, colors=color, cmap=cmap, **kwargs)
        if labels:
            fmt = "%1." + str(decimals) + "f"
            ax.clabel(cs, fmt=fmt)
        if return_contours:
            return ax, cs
        return ax

    def headalongline(self, *args, **kwargs):
        """Plot head along a line.

        This method should be implemented by subclasses to provide
        model-specific head plotting functionality.

        Raises
        ------
        NotImplementedError
            If not implemented in subclass
        """
        raise NotImplementedError("headalongline() must be implemented in subclass")

    def quiver_xy(self, x, y, U, V, normalize=False, ax=None, figsize=None, **kwargs):
        """Plot quiver of flow vectors.

        This method should be implemented by subclasses to provide
        model-specific quiver plotting functionality.

        Parameters
        ----------
        x : 2D array
            x coordinates of grid points
        y : 2D array
            y coordinates of grid points
        z : float
            z coordinate of grid points
        normalize : bool
            whether to normalize flow vectors for plotting
        ax : matplotlib.Axes
            axes to plot on, default is None which creates a new figure
        figsize : tuple of 2 values (default is mpl default)
            size of figure
        **kwargs
            additional keyword arguments passed to ax.quiver()

        Returns
        -------
        ax : matplotlib.Axes
            axes with quiver plot
        """
        if normalize:
            speed = np.sqrt(U**2 + V**2)
            U = U / speed
            V = V / speed
        if ax is None:
            _, ax = plt.subplots(figsize=figsize)
            ax.set_aspect("equal", adjustable="box")
        ax.quiver(x, y, U, V, **kwargs)
        return ax

    def quiver_z(
        self,
        x,
        y,
        z,
        U,
        V,
        normalize=False,
        ax=None,
        figsize=None,
        **kwargs,
    ):
        """Plot quiver of flow vectors in 3D.

        This method should be implemented by subclasses to provide
        model-specific quiver plotting functionality.

        Parameters
        ----------
        x : 1D array
            x coordinates of grid points
        y : 1D array
            y coordinates of grid points
        z : 1D array
            z coordinates of grid points
        U : 2D array
            x component of flow vectors
        V : 2D array
            y component of flow vectors
        normalize : bool
            whether to normalize flow vectors for plotting
        ax : matplotlib.Axes
            axes to plot on, default is None which creates a new figure
        figsize : tuple of 2 values (default is mpl default)
            size of figure
        **kwargs
            additional keyword arguments passed to ax.quiver()

        Returns
        -------
        ax : matplotlib.Axes
            axes with quiver plot
        """
        s = x if len(y) == 1 else y
        if normalize:
            speed = np.sqrt(U**2 + V**2)
            U = U / speed
            V = V / speed
        if ax is None:
            _, ax = plt.subplots(1, 1, figsize=figsize)
        ax.quiver(s, z, U, V, **kwargs)
        return ax


class PlotBaseXsection(PlotBase):
    """Base class for cross-section plotting.

    This class provides methods for plotting cross-sections of aquifer models.
    It is intended to be subclassed by specific model types that implement
    the required plotting functionality.

    Only cross-section plotting routines are supported. The cross-section
    lies along the x-axis (y = 0), so the y-coordinate is not part of the
    method signatures. Methods that require plan-view (x, y) coordinates,
    such as :meth:`topview` and :meth:`contour`, raise ``NotImplementedError``.

    Attributes
    ----------
    _ml : ModelXsection
        The model object containing aquifer data and parameters.
    """

    def __init__(self, ml):
        """Initialize the PlotBaseXsection with a model.

        Parameters
        ----------
        ml : ModelXsection
            The model object containing aquifer data and parameters.
        """
        super().__init__(ml)

    # ------------------------------------------------------------------
    # Methods not supported for cross-section models
    # ------------------------------------------------------------------

    @_unsupported
    def topview(self, *args, **kwargs):
        """Plot top-view.

        Not supported for cross-section models.

        Raises
        ------
        NotImplementedError
            Always raised; use :meth:`xsection` instead.
        """
        raise NotImplementedError(
            "topview() is not supported for cross-section models, use xsection()"
        )

    @_unsupported
    def topview_and_xsection(self, *args, **kwargs):
        """Plot top-view above and cross-section below.

        Not supported for cross-section models.

        Raises
        ------
        NotImplementedError
            Always raised; use :meth:`xsection` instead.
        """
        raise NotImplementedError(
            "topview_and_xsection() is not supported for cross-section models, "
            "use xsection()"
        )

    @_unsupported
    def contour(self, *args, **kwargs):
        """Plot head contours in plan view.

        Not supported for cross-section models.

        Raises
        ------
        NotImplementedError
            Always raised; use :meth:`vcontour_array` instead.
        """
        raise NotImplementedError(
            "contour() is not supported for cross-section models, use vcontour_array()"
        )

    @_unsupported
    def contour_array(self, *args, **kwargs):
        """Contour array in plan view.

        Not supported for cross-section models.

        Raises
        ------
        NotImplementedError
            Always raised; use :meth:`vcontour_array` instead.
        """
        raise NotImplementedError(
            "contour_array() is not supported for cross-section models, "
            "use vcontour_array()"
        )

    @_unsupported
    def quiver_xy(self, *args, **kwargs):
        """Plot quiver of flow vectors in plan view.

        Not supported for cross-section models.

        Raises
        ------
        NotImplementedError
            Always raised; use :meth:`quiver_z` instead.
        """
        raise NotImplementedError(
            "quiver_xy() is not supported for cross-section models, use quiver_z()"
        )

    @_unsupported
    def headalongline(self, *args, **kwargs):
        """Plot head along a line given by x and y coordinates.

        Not supported for cross-section models, where the cross-section lies
        along the x-axis (y = 0).

        Raises
        ------
        NotImplementedError
            Always raised.
        """
        raise NotImplementedError(
            "headalongline() with (x, y) arguments is not supported for "
            "cross-section models"
        )

    # ------------------------------------------------------------------
    # Supported cross-section methods (adapters around the base methods)
    # ------------------------------------------------------------------

    def xsection(
        self,
        x1=None,
        x2=None,
        labels: bool = True,
        params: bool = False,
        names: bool = False,
        ax=None,
        fmt: str | None = None,
        units: dict | None = None,
        layer_names: tuple | dict = ("aquifer", "leaky layer"),
        hstar: float | None = None,
        boundaries: bool = True,
        sep: Literal[", ", "\n"] = ", ",
        ha: str = "center",
        **kwargs,
    ):
        r"""Plot cross-section of model.

        This is a shared method that handles cross-section plotting for both
        steady and transient models. The method automatically adapts the parameter
        labels based on the model type.

        Parameters
        ----------
        x1, x2 : float, optional
            x-coordinates of the start and end points of the cross-section.
            If both are omitted, the extent is derived from the model elements.
            The cross-section lies along the x-axis (y = 0), so the horizontal
            axis is always the x-axis and cannot be overridden.
        labels : bool, optional
            add layer numbering labels to plot
        params : bool, optional
            add parameter values to plot
        names : bool, optional
            add inhomogeneity names to plot, only supported for cross-section models.
        ax : matplotlib.Axes, optional
            axes to plot on, default is None which creates a new figure
        fmt : str, optional
            format string for parameter values, e.g. '.2f' for 2 decimals
        units : dict, optional
            dictionary with units keyed by timflow parameter names,
            e.g. {'kaq': 'm/d', 'c': 'd', 'Saq': 'm$^{-1}$', 'Sll': 'm$^{-1}$'}
        layer_names : 2-tuple or dict
            words to use for aquifers and leaky layers, default is
            ('aquifer', 'leaky layer').
            If a dict is provided, it maps layer type and number to a name,
            e.g. {'aquifer 0': 'top aquifer', 'leaky layer 1': 'clay layer'}
        hstar : float, optional
            override hstar value for plotting water level in transient
            1D inhomogeneities that use hstar, useful for plotting pretty
            cross-sections when reference level is not equal to 0.
        boundaries : bool, optional
            whether to plot aquifer boundaries for cross-section models,
            default is True
        sep : str
            Separator between parameters, either ", " or "\n"
        ha : str, optional
            Horizontal alignment for parameter labels. Defaults to "center".
        **kwargs
            passed on to all ax.plot calls

        Returns
        -------
        ax : matplotlib.Axes
            axes with plot
        """
        if x1 is None and x2 is None:
            xy = None  # extent is derived from the model elements
        elif x1 is None or x2 is None:
            raise ValueError("provide both x1 and x2, or neither")
        else:
            xy = [(x1, 0), (x2, 0)]
        # horizontal_axis is pinned to "x" for cross-section models
        kwargs.pop("horizontal_axis", None)
        return super()._xsection(
            xy=xy,
            labels=labels,
            params=params,
            names=names,
            ax=ax,
            fmt=fmt,
            units=units,
            layer_names=layer_names,
            hstar=hstar,
            boundaries=boundaries,
            horizontal_axis="x",
            sep=sep,
            ha=ha,
            **kwargs,
        )

    def vcontour_array(
        self,
        x,
        arr,
        levels=20,
        labels=True,
        decimals=0,
        color=None,
        cmap=None,
        vinterp=True,
        ax=None,
        figsize=None,
        layout=True,
        return_contours=False,
        **kwargs,
    ):
        """Contour array in vertical cross-section.

        This method derives the vertical coordinates based on the model layers.
        It assumes that the input array has shape (layers, len(x)). Use vinterp
        to control whether to interpolate between layer centers or use constant
        values within each layer.

        Parameters
        ----------
        x : 1D array
            horizontal coordinates of grid points
        arr : 2D array
            array to contour, shape (naq, len(x))
        levels : integer or array (default 20)
            levels that are contoured
        labels : boolean (default True)
            print labels along contours
        decimals : integer (default 0)
            number of decimals of labels along contours
        color : str or list of strings
            color of contour lines
        cmap : str or matplotlib colormap
            colormap for contour lines, only used if color is None
        vinterp : boolean
            when True, interpolate between centers of layers
            when False, constant value vertically in each layer
        ax : matplotlib.Axes
            axes to plot on, default is None which creates a new figure
        figsize : tuple of 2 values (default is mpl default)
            size of figure
        layout : boolean
            plot layout if True
        return_contours : bool
            if True, return contour set, default is False
        **kwargs
            additional keyword arguments passed to ax.contour()

        Returns
        -------
        cs : contour set
        """
        # horizontal_axis is pinned to "x" for cross-section models
        kwargs.pop("horizontal_axis", None)
        return self._vcontour_array(
            x=x,
            y=np.zeros_like(x),
            arr=arr,
            levels=levels,
            labels=labels,
            decimals=decimals,
            color=color,
            cmap=cmap,
            vinterp=vinterp,
            ax=ax,
            figsize=figsize,
            layout=layout,
            horizontal_axis="x",
            return_contours=return_contours,
            **kwargs,
        )

    def quiver_z(
        self,
        x,
        z,
        U,
        V,
        normalize=False,
        ax=None,
        figsize=None,
        **kwargs,
    ):
        """Plot quiver of flow vectors in vertical cross-section.

        Parameters
        ----------
        x : 1D array
            x coordinates of grid points
        z : 1D array
            z coordinates of grid points
        U : 2D array
            x component of flow vectors
        V : 2D array
            y component of flow vectors
        normalize : bool
            whether to normalize flow vectors for plotting
        ax : matplotlib.Axes
            axes to plot on, default is None which creates a new figure
        figsize : tuple of 2 values (default is mpl default)
            size of figure
        **kwargs
            additional keyword arguments passed to ax.quiver()

        Returns
        -------
        ax : matplotlib.Axes
            axes with quiver plot
        """
        # Call PlotBase.quiver_z explicitly: with multiple inheritance
        # (e.g. PlotSteadyXsection(PlotBaseXsection, PlotSteady)) super() here
        # resolves to PlotSteady.quiver_z.
        return PlotBase.quiver_z(
            self,
            x=x,
            y=np.zeros(1),
            z=z,
            U=U,
            V=V,
            normalize=normalize,
            ax=ax,
            figsize=figsize,
            **kwargs,
        )
