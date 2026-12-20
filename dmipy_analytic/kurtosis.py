"""Diffusion kurtosis for linear encoding, beside :mod:`dmipy_analytic.gaussian`.

The normalized signal retains the second and fourth cumulants of the displacement distribution. With the
Gaussian convention ``B = b n n^T`` for a unit b-vector ``n``, ``b`` is in s/m^2 and the first term of
``ln(S / S0)`` is ``-<B, D>``. This is a low-b expansion with log-signal error of order ``b^3``.
The signal uses the floating-point precision of the Gaussian term.

Sources are Jensen et al. (2005), Magn. Reson. Med. 53:1432-1440, Eq. 5 (doi:10.1002/mrm.20508), and
Tabesh et al. (2011), Magn. Reson. Med. 65:823-836, Eq. 1 (doi:10.1002/mrm.22655).
"""

import numpy as np

from .gaussian import _directional_diffusivity

__all__ = ["directional", "tensor"]


def _signal(xp, gaussian_exponent, weighted_diffusivity, excess_kurtosis):
    correction = weighted_diffusivity * (xp.multiply(weighted_diffusivity, excess_kurtosis) / 6.0)
    exponent_dtype = xp.result_type(gaussian_exponent, 0.0)
    return xp.exp(gaussian_exponent + correction.astype(exponent_dtype))


def _directional(xp, b, diffusivity, kurtosis):
    weighted_diffusivity = xp.multiply(b, diffusivity)
    return _signal(xp, -weighted_diffusivity, weighted_diffusivity, kurtosis)


def directional(b, diffusivity, kurtosis):
    """The attenuation along a fixed direction, ``exp(-b D_app + (b D_app)^2 K_app / 6)``.

    Parameters
    ----------
    b : float or array_like
        The b-value, s/m^2.
    diffusivity : float
        Apparent diffusivity ``D_app`` along the direction, m^2/s.
    kurtosis : float
        Dimensionless apparent excess kurtosis ``K_app`` along the same direction.
    """
    return _directional(np, b, diffusivity, kurtosis)


def _tensor(xp, b, direction, diffusion_tensor, kurtosis_tensor):
    apparent_diffusivity = _directional_diffusivity(xp.einsum, direction, diffusion_tensor)
    mean_diffusivity = xp.trace(diffusion_tensor) / 3.0
    directional_kurtosis = xp.einsum("mi,mj,mk,ml,ijkl->m", direction, direction, direction, direction, kurtosis_tensor)
    return _signal(xp, -xp.multiply(b, apparent_diffusivity), xp.multiply(b, mean_diffusivity), directional_kurtosis)


def tensor(b, direction, diffusion_tensor, kurtosis_tensor):
    """The attenuation from the full diffusion and kurtosis tensors under linear encoding.

    The Gaussian term uses ``D_app = n^T D n``. The correction is
    ``(b MD)^2 W[n,n,n,n] / 6``, with ``MD = trace(D) / 3``. This is the directional
    correction since ``D_app^2 K_app = MD^2 W[n,n,n,n]``. The expression uses the product
    directly and is defined even for directions with zero apparent diffusivity.

    Parameters
    ----------
    b : float or array_like, shape (m,)
        The b-value in s/m^2, shared or given per measurement.
    direction : array_like, shape (m, 3)
        Unit b-vectors as in :func:`dmipy_analytic.gaussian.tensor`. A b = 0 row may have a zero vector.
    diffusion_tensor : array_like, shape (3, 3)
        The symmetric diffusion tensor ``D``, m^2/s.
    kurtosis_tensor : array_like, shape (3, 3, 3, 3)
        The fully symmetric, dimensionless kurtosis tensor ``W`` in Cartesian index order.
    """
    return _tensor(np, b, direction, diffusion_tensor, kurtosis_tensor)
