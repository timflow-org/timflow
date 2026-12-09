"""Aquifer data structures and helpers for transient flow.

Defines `AquiferData` and `Aquifer` used to store aquifer properties
and derived parameters used for computations throughout TTim.

Example::

    aq = SimpleAquifer(naq=2)
"""

import numpy as np
import pandas as pd

from timflow.transient.invlapnumba import invlapcomp
from timflow.transient.stripareasink import HstarXsection


class AquiferData:
    def __init__(
        self,
        model,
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
        kzoverkh=None,
        model3d=False,
        name=None,
    ):
        """Kzoverkh and model3d only need to be specified when model is model3d."""
        self.model = model
        self.kaq = np.atleast_1d(kaq).astype(float)
        self.z = np.atleast_1d(z).astype(float)
        self.naq = len(self.kaq)
        self.nlayers = len(self.z) - 1
        self.Haq = np.atleast_1d(Haq).astype(float)
        self.Hll = np.atleast_1d(Hll).astype(float)
        self.T = self.kaq * self.Haq
        self.Tcol = self.T.reshape(self.naq, 1)
        self.c = np.atleast_1d(c).astype(float)
        self.c[self.c > 1e100] = 1e100
        self.Saq = np.atleast_1d(Saq).astype(float)
        self.Sll = np.atleast_1d(Sll).astype(float)
        self.Sll[self.Sll < 1e-20] = 1e-20  # Cannot be zero
        self.leffaq = np.atleast_1d(leffaq).astype(float)
        self.leffll = np.atleast_1d(leffll).astype(float)
        self.poraq = np.atleast_1d(poraq).astype(float)
        self.porll = np.atleast_1d(porll).astype(float)
        self.ltype = np.atleast_1d(ltype)
        self.zaqtop = self.z[:-1][self.ltype == "a"]
        self.zaqbot = self.z[1:][self.ltype == "a"]
        self.layernumber = np.zeros(self.nlayers, dtype=int)
        self.layernumber[self.ltype == "a"] = np.arange(self.naq)
        self.layernumber[self.ltype == "l"] = np.arange(self.nlayers - self.naq)
        if self.ltype[0] == "a":
            # first leaky layer below first aquifer layer
            self.layernumber[self.ltype == "l"] += 1
            if self.c[0] != 1e100:  # this check works because max value is set to 1e100
                assert len(self.c) == (self.naq - 1), (
                    "If topboundary='conf', len(c) should be naq-1"
                )
                # add confined resistance for first layer
                self.c = np.hstack((1e100, self.c))
        self.topboundary = topboundary[:3]
        self.phreatictop = phreatictop
        self.kzoverkh = kzoverkh
        if self.kzoverkh is not None:
            self.kzoverkh = np.atleast_1d(self.kzoverkh).astype(float)
            if len(self.kzoverkh) == 1:
                self.kzoverkh = self.kzoverkh * np.ones(self.naq)
        self.model3d = model3d
        if self.model3d:
            assert self.kzoverkh is not None, "model3d specified without kzoverkh"
            assert self.topboundary.startswith("con") or self.topboundary.startswith(
                "phr"
            ), "Error: For Model3D, only 'confined' topboundary is currently implemented."
        self.area = 1e200  # Smaller than default of ml.aq so that inhom is found
        self.name = name
        # set reference to top boundary element for background aquifers and inhoms
        self.topbc = None  # top boundary condition element, if any

    def __repr__(self):
        if self.topboundary.startswith("con"):
            topbound = "confined"
        elif self.topboundary.startswith("phr"):
            topbound = "phreatic"
        elif self.topboundary.startswith("lea"):
            topbound = "leaky"
        elif self.topboundary.startswith("sem"):
            topbound = "semi-confined"
        else:
            topbound = "unknown"  # should not happen
            raise ValueError("Invalid topboundary. Use 'confined', 'semi' or 'leaky'.")
        return f"Inhom Aquifer: {self.naq} aquifer(s) with {topbound} top boundary"

    def initialize(self):
        """Initialize the aquifer data.

        Attributes
        ----------
        eigval[naq, npval]:
            Array with eigenvalues
        lab[naq, npval]:
            Array with lambda values
        lab2[naq, nint, npint]:
            Array with lambda values reorganized per interval
        eigvec[naq, naq, npval]:
            Array with eigenvector matrices
        coef[naq ,naq, npval]:
            Array with coefficients coef[ilayers, :, np] are the coefficients if the
            element is in ilayers belonging to Laplace parameter number np.
        """
        # Recompute T for when kaq is changed
        self.T = self.kaq * self.Haq
        self.Tcol = self.T.reshape(self.naq, 1)
        # Compute Saq and Sll
        self.Scoefaq = self.Saq * self.Haq
        self.Scoefll = self.Sll * self.Hll
        # Compute kappa (hydraulic conductivity of leaky layer)
        self.kappa = self.Hll / self.c
        if (self.topboundary == "con") and self.phreatictop:
            self.Scoefaq[0] = self.Scoefaq[0] / self.Haq[0]
        elif self.topboundary == "phr":
            self.Scoefaq[0] = self.Scoefaq[0] / self.Haq[0]
        elif (self.topboundary == "lea") and self.phreatictop:
            self.Scoefll[0] = self.Scoefll[0] / self.Hll[0]
        self.D = self.T / self.Scoefaq
        # Compute c if model3d for when kaq is changed
        if self.model3d:
            self.c[1:] = 0.5 * self.Haq[:-1] / (
                self.kzoverkh[:-1] * self.kaq[:-1]
            ) + 0.5 * self.Haq[1:] / (self.kzoverkh[1:] * self.kaq[1:])
        #
        self.eigval = np.zeros((self.naq, self.model.npval), dtype=complex)
        self.lab = np.zeros((self.naq, self.model.npval), dtype=complex)
        self.eigvec = np.zeros((self.naq, self.naq, self.model.npval), dtype=complex)
        # coef is Vinv.T
        self.coef = np.zeros((self.naq, self.naq, self.model.npval), dtype=complex)
        bmat = np.diag(np.ones(self.naq))
        self.a = np.zeros((self.model.npval, len(self.c)), dtype=complex)
        self.b = np.zeros((self.model.npval, len(self.c)), dtype=complex)
        self.d = np.zeros(self.model.npval, dtype=complex)
        self.alpha = np.zeros((len(self.c), self.model.npval), dtype=complex)

        for i in range(self.model.npval):
            w, v, a, b, dzero = self.compute_lab_eigvec(self.model.p[i])
            self.a[i] = a
            self.b[i] = b
            self.d[i] = dzero
            self.alpha[:, i] = np.sqrt(self.model.p[i] * self.Sll / self.kappa)
            # Eigenvectors are columns of v
            self.eigval[:, i] = w
            self.eigvec[:, :, i] = v
            self.coef[:, :, i] = np.linalg.solve(v, bmat).T
        self.lab = 1.0 / np.sqrt(self.eigval)
        self.lab2 = self.lab.copy()
        self.lab2 = self.lab2.reshape((self.naq, self.model.nint, self.model.npint))
        self.lababs = np.abs(self.lab2[:, :, 0])  # used to check distances
        self.eigvec2 = self.eigvec.copy()
        self.eigvec2 = self.eigvec2.reshape(
            (self.naq, self.naq, self.model.nint, self.model.npint)
        )

    def compute_lab_eigvec(self, p, returnA=False, B=None):
        sqrtpSc = np.sqrt(p * self.Scoefll * self.c)
        a, b = np.zeros_like(sqrtpSc), np.zeros_like(sqrtpSc)
        dzero = 0j
        small = np.abs(sqrtpSc) < 200
        a[small] = sqrtpSc[small] / np.tanh(sqrtpSc[small])
        b[small] = sqrtpSc[small] / np.sinh(sqrtpSc[small])
        a[~small] = sqrtpSc[~small] / (
            (1.0 - np.exp(-2.0 * sqrtpSc[~small]))
            / (1.0 + np.exp(-2.0 * sqrtpSc[~small]))
        )
        b[~small] = (
            sqrtpSc[~small]
            * 2.0
            * np.exp(-sqrtpSc[~small])
            / (1.0 - np.exp(-2.0 * sqrtpSc[~small]))
        )
        d0 = p / self.D
        if B is not None:
            d0 = d0 * B  # B is vector of load efficiency parameters
        d0[:-1] += a[1:] / (self.c[1:] * self.T[:-1])
        d0[1:] += a[1:] / (self.c[1:] * self.T[1:])
        if self.topboundary[:3] == "lea":
            dzero = sqrtpSc[0] * np.tanh(sqrtpSc[0])
            d0[0] += dzero / (self.c[0] * self.T[0])
        elif self.topboundary[:3] == "sem":
            d0[0] += a[0] / (self.c[0] * self.T[0])

        dm1 = -b[1:] / (self.c[1:] * self.T[:-1])
        dp1 = -b[1:] / (self.c[1:] * self.T[1:])
        A = np.diag(dm1, -1) + np.diag(d0, 0) + np.diag(dp1, 1)
        if returnA:
            return A
        w, v = np.linalg.eig(A)
        # sorting moved here
        index = np.argsort(abs(w))[::-1]
        w = w[index]
        v = v[:, index]
        return w, v, a, b, dzero

    def head_to_potential(self, h, layers):
        return h * self.Tcol[layers]

    def potential_to_head(self, pot, layers):
        return pot / self.Tcol[layers]

    def is_inside(self, x, y):
        raise NotImplementedError(
            f"Must overload is_inside in {self.__class__.__name__} class."
        )

    def in_which_layer(self, z):
        """Get layer given elevation z.

        Returns -9999 if above top of system, +9999 if below bottom of system, negative
        for in leaky layer.

        leaky layer -n is on top of aquifer n
        """
        if z > self.zt[0]:
            return -9999
        for i in range(self.naq - 1):
            if z >= self.zb[i]:
                return i
            if z > self.zt[i + 1]:
                return -i - 1
        if z >= self.zb[self.naq - 1]:
            return self.naq - 1
        return +9999

    def findlayer(self, z):
        """Returns layer-number, layer-type and model-layer-number."""
        if z > self.z[0]:
            modellayer = -1
            ltype = "above"
            layernumber = None
        elif z < self.z[-1]:
            modellayer = len(self.layernumber)
            ltype = "below"
            layernumber = None
        else:
            modellayer = np.argwhere((z <= self.z[:-1]) & (z >= self.z[1:]))[0, 0]
            layernumber = self.layernumber[modellayer]
            ltype = self.ltype[modellayer]
        return layernumber, ltype, modellayer

    def summary(self):
        if self.nlayers == self.naq:
            model3d = True
            add_cols = ["kzoverkh"]
        else:
            model3d = False
            add_cols = []
        summary = pd.DataFrame(
            index=range(self.nlayers),
            columns=["layer", "layer_type", "H", "k_h"] + add_cols + ["c", "S_s"],
        )
        summary.index.name = "#"
        layertype = {"a": "aquifer", "l": "leaky layer"}
        summary["layer_type"] = [layertype[lt] for lt in self.ltype]
        maskaq = self.ltype == "a"
        if self.topboundary.startswith("con"):
            summary.loc[maskaq, "H"] = self.Haq
            summary.loc[maskaq, "k_h"] = self.kaq
            summary.loc[maskaq, "S_s"] = self.Saq
            if model3d:
                summary.loc[maskaq, "c"] = self.c
                summary.loc[0, "c"] = np.nan  # reset confined resistance to nan
                summary.loc[maskaq, "kzoverkh"] = self.kzoverkh
            else:
                summary.loc[~maskaq, "c"] = self.c
                summary.loc[~maskaq, "S_s"] = self.Sll

        else:
            summary.loc[maskaq, "H"] = self.Haq
            summary.loc[maskaq, "k_h"] = self.kaq
            summary.loc[maskaq, "S_s"] = self.Saq
            if model3d:
                summary.loc[~maskaq, "H"] = self.Hll[0]
                summary.loc[maskaq, "c"] = self.c
                summary.loc[maskaq, "kzoverkh"] = self.kzoverkh
            else:
                summary.loc[~maskaq, "H"] = self.Hll
                summary.loc[~maskaq, "c"] = self.c
                summary.loc[~maskaq, "S_s"] = self.Sll
        summary.loc[:, "layer"] = self.layernumber
        return summary  # .set_index("layer")

    def headsemitoplayer(self, x, y, z, t):
        z = np.atleast_1d(z)
        t = np.atleast_1d(t)
        rv = np.zeros((len(z), len(t)))
        # find if there is HstarXsection
        for e in self.model.elementlist:
            if isinstance(e, HstarXsection):
                if e.aq == self:
                    if x >= e.x1 and x <= e.x2:
                        break
        else:
            return rv
        htop = np.zeros((1, self.model.npval), dtype=complex)
        htop[0] = 1 / self.model.p
        for iz in range(len(z)):
            if z[iz] <= self.z[0] and z[iz] >= self.zaqtop[0]:
                eta = (
                    htop * np.sinh(self.alpha[0] * (z[iz] - self.zaqtop[0]))
                ) / np.sinh(self.alpha[0] * self.Hll[0])
                eta = eta[:, np.newaxis, :]
                rv[iz] = invlapcomp(
                    t,
                    eta,
                    self.model.npint,
                    self.model.M,
                    self.model.tintervals,
                    np.array(len(e.tstart) * [0]),
                    e.tstart,
                    e.bc,
                    1,
                )
        return rv

    def diffusivity(self):
        """Aquifer diffusivity D = T / S in m^2/d.

        For a phreatic top layer the storage coefficient is the specific
        yield Saq (dimensionless) instead of S_s * H.
        """
        S = self.Saq * self.Haq
        if self.topboundary.startswith("phr") or (
            self.topboundary.startswith("con") and self.phreatictop
        ):
            S[0] = self.Saq[0]
        return (self.kaq * self.Haq) / S


class Aquifer(AquiferData):
    def __init__(
        self,
        model,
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
        kzoverkh=None,
        model3d=False,
    ):
        super().__init__(
            model,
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
        self.inhomdict = {}
        self.area = 1e300  # Needed to find smallest inhomogeneity

    def __repr__(self):
        if self.topboundary.startswith("con"):
            topbound = "confined"
        elif self.topboundary.startswith("lea"):
            topbound = "leaky"
        elif self.topboundary.startswith("sem"):
            topbound = "semi-confined"
        else:
            topbound = "unknown"  # should not happen
        return f"Background Aquifer: {self.naq} aquifer(s) with {topbound} top boundary"

    def initialize(self):
        super().initialize()
        # 2 passes to ensure all data is present prior to creating elements
        for inhom in self.inhomdict.values():
            inhom.initialize()
        for inhom in self.inhomdict.values():
            inhom.create_elements()

    def is_inside(self, x, y):
        return True

    def find_aquifer_data(self, x, y):
        rv = self
        for aq in self.inhomdict.values():
            if aq.is_inside(x, y):
                if aq.area < rv.area:
                    rv = aq
        return rv

    def add_inhom(self, inhom):
        inhom_number = len(self.inhomdict)
        if inhom.name is None:
            inhom.name = f"inhom{inhom_number}"
        if inhom.name in self.inhomdict:
            raise ValueError(f"Inhomogeneity name '{inhom.name}' already exists.")
        self.inhomdict[inhom.name] = inhom
        self.model.initialized = False
        return inhom_number

    def remove_inhom(self, inhom):
        if inhom.name in self.inhomdict:
            del self.inhomdict[inhom.name]
            self.model.initialized = False
        else:
            raise ValueError(f"Inhomogeneity name '{inhom.name}' not found.")


class SimpleAquifer(Aquifer):
    def __init__(self, model, naq):
        self.model = model
        self.naq = naq
        self.inhomdict = {}
        self.area = 1e300  # Needed to find smallest inhomogeneity

    def __repr__(self):
        return f"Simple Aquifer: {self.naq} aquifer(s)"

    def initialize(self):
        # 2 passes to ensure all data is present prior to creating elements
        for inhom in self.inhomdict.values():
            inhom.initialize()
        for inhom in self.inhomdict.values():
            inhom.create_elements()
