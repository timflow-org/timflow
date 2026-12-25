import numpy as np
from scipy.special import exp1

from timflow import transient as ttim

T = 500
S = 1e-3
r = 30
Q = 788


def theis(r, t, T, S, Q):
    u = r**2 * S / (4 * T * t)
    h = -Q / (4 * np.pi * T) * exp1(u)
    return h


def theisQr(r, t, T, S, Q):
    u = r**2 * S / (4 * T * t)
    Qr = -Q / (2 * np.pi) * np.exp(-u) / r
    return Qr


def test_theis_well1():
    t = np.logspace(-4, 1, 10)
    h1 = theis(r, t, T, S, Q)

    ml = ttim.ModelMaq(kaq=50, z=[10, 0], Saq=S / 10, tmin=1e-4, tmax=10)
    ttim.Well(ml, 0, 0, rw=0.3, tsandQ=[(0, Q)])
    ml.solve()
    h2 = ml.head(r, 0, t)[0]

    assert np.allclose(h1, h2, atol=1e-4), "h1 and h2 not all close Theis well 1"


def test_theis_off():
    # turn Theis off
    t = np.logspace(-1, 1, 10)

    h1 = theis(r, t, T, S, Q)
    h1[t > 5] -= theis(r, t[t > 5] - 5, T, S, Q)

    ml = ttim.ModelMaq(kaq=50, z=[10, 0], Saq=S / 10, tmin=1e-4, tmax=10)
    ttim.Well(ml, 0, 0, rw=0.3, tsandQ=[(0, Q), (5, 0)])
    ml.solve()
    h2 = ml.head(r, 0, t)[0]

    assert np.allclose(h1, h2, atol=1e-4), "h1 and h2 not all close Theis well 2"


def test_theis_nans_well1():
    # test nan values for Theis well 1
    t = np.array([0.08, 0.09, 0.1, 1, 5, 9])
    h1 = theis(r, t, T, S, Q)

    tmin = 0.1
    ml = ttim.ModelMaq(kaq=50, z=[10, 0], Saq=S / 10, tmin=tmin, tmax=10)
    ttim.Well(ml, 0, 0, rw=0.3, tsandQ=[(0, Q)])
    ml.solve()
    h2 = ml.head(r, 0, t)[0]

    a = np.isnan(h2)
    b = t < tmin

    assert np.all(a == b), "nans not in the right spot for tmin"
    assert np.allclose(h1[~b], h2[~b], atol=1e-4)


def test_theis_nans_well2():
    # test nan values for Theis well 2

    t = np.array([0.08, 0.09, 0.1, 1, 5, 5.03, 9])
    h1 = theis(r, t, T, S, Q)
    h1[t > 5] -= theis(r, t[t > 5] - 5, T, S, Q)

    tmin = 0.1
    ml = ttim.ModelMaq(kaq=50, z=[10, 0], Saq=S / 10, tmin=tmin, tmax=10)
    ttim.Well(ml, 0, 0, rw=0.3, tsandQ=[(0, Q), (5, 0)])
    ml.solve()
    h2 = ml.head(r, 0, t)[0]

    a = np.isnan(h2)
    b = (t < tmin) | ((t > 5) & (t < 5.1))

    assert np.all(a == b), "nans not in the right spot for tmin"
    assert np.allclose(h1[~b], h2[~b], atol=1e-4)


def test_theis_Qr():
    ### test for Qr ########################
    t = np.array([0.08, 0.09, 0.1, 1, 5, 5.03, 9])
    Qr1 = theisQr(r, t, T, S, Q)

    ml = ttim.ModelMaq(kaq=50, z=[10, 0], Saq=S / 10.0, tmin=1e-4, tmax=10)
    ttim.Well(ml, 0, 0, rw=0.3, tsandQ=[(0, Q)])
    ml.solve()
    Qr2 = ml.disvec(r, 0, t)[0][0]

    assert np.allclose(Qr1, Qr2, atol=1e-4), "Qr1 and Qr2 not all close Theis well 1"


def test_theis_Qr_off():
    # turn Theis off
    t = np.logspace(-1, 1, 10)

    Qr1 = theisQr(r, t, T, S, Q)
    Qr1[t > 5] -= theisQr(r, t[t > 5] - 5, T, S, Q)

    ml = ttim.ModelMaq(kaq=50, z=[10, 0], Saq=S / 10, tmin=1e-4, tmax=10)
    ttim.Well(ml, 0, 0, rw=0.3, tsandQ=[(0, Q), (5, 0)])
    ml.solve()
    Qr2 = ml.disvec(r, 0, t)[0][0]

    assert np.allclose(Qr1, Qr2, atol=1e-4), "Qr1 and Qr2 not all close Theis well 2"


def test_theis_Qr_nans_well1():
    # test nan values for Theis well 1
    t = np.array([0.08, 0.09, 0.1, 1, 5, 9])
    Qr1 = theisQr(r, t, T, S, Q)

    tmin = 0.1
    ml = ttim.ModelMaq(kaq=50, z=[10, 0], Saq=S / 10, tmin=tmin, tmax=10)
    ttim.Well(ml, 0, 0, rw=0.3, tsandQ=[(0, Q)])
    ml.solve()
    Qr2 = ml.disvec(r, 0, t)[0][0]

    a = np.isnan(Qr2)
    b = t < tmin

    assert np.all(a == b), "nans not in the right spot for tmin"
    assert np.allclose(Qr1[~b], Qr2[~b], atol=1e-4)


def test_theis_Qr_nans_well2():
    # test nan values for Theis well 2

    t = np.array([0.08, 0.09, 0.1, 1, 5, 5.03, 9])
    Qr1 = theisQr(r, t, T, S, Q)
    Qr1[t > 5] -= theisQr(r, t[t > 5] - 5, T, S, Q)

    tmin = 0.1
    ml = ttim.ModelMaq(kaq=50, z=[10, 0], Saq=S / 10, tmin=tmin, tmax=10)
    ttim.Well(ml, 0, 0, rw=0.3, tsandQ=[(0, Q), (5, 0)])
    ml.solve()
    h2 = ml.head(r, 0, t)[0]
    Qr2 = ml.disvec(r, 0, t)[0][0]

    a = np.isnan(h2)
    b = (t < tmin) | ((t > 5) & (t < 5.1))

    assert np.all(a == b), "nans not in the right spot for tmin"
    assert np.allclose(Qr1[~b], Qr2[~b], atol=1e-4)


def test_disvec_integer_layers():
    # layers can be an integer, a list or an array
    t = np.logspace(-2, 1, 4)
    ml = ttim.ModelMaq(
        kaq=[10, 20], z=[0, -10, -12, -30], c=[100], Saq=[1e-4, 1e-4], tmin=1e-3, tmax=100
    )
    ttim.Well(ml, 0, 0, rw=0.1, tsandQ=[(0, 100)], layers=1)
    ml.solve(silent=True)
    qx0, qy0 = ml.disvec(r, 0, t, layers=[1])
    qx1, qy1 = ml.disvec(r, 0, t, layers=1)
    assert qx1.shape == (1, len(t))
    np.testing.assert_allclose(qx1, qx0)
    np.testing.assert_allclose(qy1, qy0)
    x = np.array([10.0, 20.0, 30.0])
    qxa0, _ = ml.disvecalongline(x, np.zeros(3), t, layers=[1])
    qxa1, _ = ml.disvecalongline(x, np.zeros(3), t, layers=1)
    assert qxa1.shape == (1, len(t), 3)
    np.testing.assert_allclose(qxa1, qxa0)
    np.testing.assert_allclose(
        ml.potential(r, 0, t, layers=1), ml.potential(r, 0, t, layers=[1])
    )
