"""Independent probability checks for the Kent projection reference."""
import numpy as np
import pytest
from scipy.integrate import quad
from scipy.stats import chi2

from rabbit_jax.mcstat import weighted_chi2_sf


@pytest.mark.parametrize("scale", [1.e-12, 1., 1.e8])
def test_sum_of_exponentials(scale):
    weights = np.array([1., 2., 1., 2.])
    for x in (0., .5, 5., 20., 80., 400., 800., 1800., 2600., 5.e5):
        expected = 2.*np.exp(-x/4.) - np.exp(-x/2.)
        p = weighted_chi2_sf(x * scale, weights * scale)
        if x <= 10.:
            assert p == pytest.approx(expected, abs=2.e-9)
        else:
            assert p == pytest.approx(expected, rel=1.e-9, abs=0.)


@pytest.mark.parametrize("small", [.0001, .25, .99])
def test_angular_reference(small):
    # Conditional on the polar angle the squared radius has two degrees
    # of freedom. This oracle has a positive, non-oscillating integrand.
    for x in (.3, 1.5, 5., 12., 125., 900., 524305.44818):
        def ratio(a):
            w = np.cos(a)**2 + small*np.sin(a)**2
            return np.exp(.5*x*(1.-1./w))
        expected = quad(ratio, 0., np.pi/2., epsabs=1.e-12)[0] * (2./np.pi) * np.exp(-.5*x)
        actual = weighted_chi2_sf(x, [1., small])
        if x <= 5.:
            assert actual == pytest.approx(expected, abs=2.e-9)
        else:
            assert actual == pytest.approx(expected, abs=0., rel=2.e-9)


def test_concentrated_and_empty():
    w = np.linspace(.5, 1., 500)
    for x in (100., 375., 450., 1100., 1.e6):
        value = weighted_chi2_sf(x, w)
        assert chi2.sf(2*x, len(w)) <= value <= chi2.sf(x, len(w))
    assert np.isnan(weighted_chi2_sf(0., [np.nan]))
    assert weighted_chi2_sf(1., []) == 0.
    assert weighted_chi2_sf(0., [1., .2]) == 1.
    assert weighted_chi2_sf(np.inf, [1., .2]) == 0.
