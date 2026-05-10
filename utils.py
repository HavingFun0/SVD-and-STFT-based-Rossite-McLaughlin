"""Spectral broadening and velocity-shift utilities."""

import numpy as np
from astropy import constants as const
from astropy import units as u
from scipy import signal


def rotational_broadening(
    dv=100 * u.m / u.s,
    N=1_000,
    vrot=5 * u.km / u.s,
    epsilon=0.5,
):
    """Return a normalized rotational broadening kernel.

    Parameters
    ----------
    dv : astropy.units.Quantity
        Velocity spacing of the kernel samples.
    N : int
        Number of samples in the kernel.
    vrot : astropy.units.Quantity
        Projected rotational velocity.
    epsilon : float
        Linear limb-darkening coefficient.

    Returns
    -------
    numpy.ndarray
        Normalized rotational broadening kernel sampled on an evenly spaced
        velocity grid.
    """
    vrot_km_s = vrot.to(u.km / u.s).value
    dv_km_s = dv.to(u.km / u.s).value

    velocity = np.arange(int(N), dtype=float) * dv_km_s
    velocity -= velocity[-1] / 2.0

    kernel_argument = 1.0 - (velocity / vrot_km_s) ** 2
    inside_profile = kernel_argument > 0.0

    kernel = np.zeros_like(velocity)
    kernel[inside_profile] = (
        2.0 * (1.0 - epsilon) * np.sqrt(kernel_argument[inside_profile])
        + 0.5 * np.pi * epsilon * kernel_argument[inside_profile]
    ) / (np.pi * vrot_km_s * (1.0 - epsilon / 3.0))

    kernel /= kernel.sum()
    return kernel


def gaussian_broadening(dv=100 * u.m / u.s, N=1_000, R=300_000):
    """Return a normalized Gaussian instrumental broadening kernel.

    Parameters
    ----------
    dv : astropy.units.Quantity
        Velocity spacing of the kernel samples.
    N : int
        Number of samples in the kernel.
    R : float
        Spectral resolving power, ``R = lambda / Delta lambda``.

    Returns
    -------
    numpy.ndarray
        Normalized Gaussian broadening kernel.
    """
    sigma_pix = (
        const.c / R / dv / (2.0 * np.sqrt(np.log(4.0)))
    ).decompose().value

    kernel = signal.windows.gaussian(int(N), std=sigma_pix)
    kernel /= kernel.sum()
    return kernel


def velocity_shift(spectrum, dv, v_shift):
    """Apply a Fourier-domain velocity shift to a spectrum.

    Parameters
    ----------
    spectrum : array_like, shape (n_wavelength,)
        Input spectrum sampled on a constant velocity grid.
    dv : astropy.units.Quantity
        Velocity spacing of adjacent spectral samples.
    v_shift : astropy.units.Quantity
        Velocity shift to apply. Positive values follow the phase convention
        defined by the Fourier exponential below.

    Returns
    -------
    numpy.ndarray
        Shifted spectrum with the same length as the input spectrum.
    """
    spectrum = np.asarray(spectrum)
    n_samples = spectrum.size
    shift_value = v_shift.to(dv.unit).value

    spectrum_fft = np.fft.rfft(spectrum, n=n_samples)
    angular_frequency = (
        -2.0j * np.pi * np.fft.rfftfreq(n_samples, d=dv.value)
    )

    return np.fft.irfft(
        spectrum_fft * np.exp(shift_value * angular_frequency),
        n=n_samples,
    )
