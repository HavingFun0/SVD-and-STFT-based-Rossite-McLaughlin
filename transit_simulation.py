"""Transit-spectrum simulation routines for rotating stellar disks."""

import numpy as np
from numpy.fft import irfft, rfft
from numpy.polynomial.legendre import leggauss
from scipy.signal import windows
from spectres.spectral_resampling_numba import spectres_numba as resample_spectrum
from tqdm import tqdm


def generate_grid_on_secant(point_a, point_b, n, grid_type="uniform"):
    """Sample points along the secant connecting two unit-circle points.

    Parameters
    ----------
    point_a, point_b : array_like, shape (2,)
        End points on the unit circle.
    n : int
        Number of interpolation nodes along the secant.
    grid_type : {"uniform", "chebyshev", "legendre"}, optional
        Node distribution used between the two end points.

    Returns
    -------
    numpy.ndarray, shape (n, 2)
        Cartesian coordinates of the sampled secant points.
    """
    point_a = np.asarray(point_a, dtype=float)
    point_b = np.asarray(point_b, dtype=float)

    if point_a.shape != (2,) or point_b.shape != (2,):
        raise ValueError("Secant end points must be two-dimensional vectors.")

    if not np.isclose(np.linalg.norm(point_a), 1.0):
        raise ValueError("The first secant end point must lie on the unit circle.")

    if not np.isclose(np.linalg.norm(point_b), 1.0):
        raise ValueError("The second secant end point must lie on the unit circle.")

    if grid_type == "uniform":
        nodes = np.linspace(-1.0, 1.0, n)
    elif grid_type == "chebyshev":
        nodes = -np.cos(np.linspace(0.0, np.pi, n))
    elif grid_type == "legendre":
        nodes, _ = leggauss(n)
    else:
        raise ValueError(
            "grid_type must be one of {'uniform', 'chebyshev', 'legendre'}."
        )

    midpoint = 0.5 * (point_a + point_b)
    half_chord = 0.5 * (point_b - point_a)
    return midpoint[np.newaxis, :] + np.outer(nodes, half_chord)


def planet_path(obliquity, impact_parameter, init_dist=1.5, n=32):
    """Return the projected planet trajectory across the stellar disk.

    The trajectory starts and ends outside the stellar disk at distance
    ``init_dist`` from the stellar center. Interior points are placed on the
    stellar limb-to-limb chord defined by the projected obliquity and impact
    parameter.

    Parameters
    ----------
    obliquity : float
        Projected obliquity angle in radians.
    impact_parameter : float
        Transit impact parameter in stellar-radius units.
    init_dist : float, optional
        Distance of the first and last trajectory points from the stellar
        center, in stellar-radius units.
    n : int, optional
        Number of trajectory points.

    Returns
    -------
    list[tuple[float, float]]
        Planet-center coordinates along the projected transit chord.
    """
    obliquity = obliquity + np.pi / 2.0
    eps = np.finfo(float).eps

    def with_endpoints(start, middle, end):
        return np.concatenate(([start], middle, [end]))

    if abs(np.sin(obliquity)) <= eps:
        x_outer = np.sqrt(init_dist**2 - impact_parameter**2)
        x_limb = np.sqrt(1.0 - impact_parameter**2)
        x_middle, _ = generate_grid_on_secant(
            (-x_limb, impact_parameter),
            (x_limb, impact_parameter),
            n - 2,
        ).T
        x_trajectory = with_endpoints(-x_outer, x_middle, x_outer)
        y_trajectory = np.full(n, impact_parameter)
        return list(zip(x_trajectory, y_trajectory))

    if abs(np.cos(obliquity)) <= eps:
        y_outer = np.sqrt(init_dist**2 - impact_parameter**2)
        y_limb = np.sqrt(1.0 - impact_parameter**2)
        _, y_middle = generate_grid_on_secant(
            (-impact_parameter, -y_limb),
            (-impact_parameter, y_limb),
            n - 2,
        ).T
        x_trajectory = np.full(n, -impact_parameter)
        y_trajectory = with_endpoints(-y_outer, y_middle, y_outer)
        return list(zip(x_trajectory, y_trajectory))

    sin_obliquity = np.sin(obliquity)
    cos_obliquity = np.cos(obliquity)
    sign_cos = np.sign(cos_obliquity)

    outer_chord_half_length = np.sqrt(init_dist**2 - impact_parameter**2)
    limb_chord_half_length = np.sqrt(1.0 - impact_parameter**2)

    x_start = -outer_chord_half_length * abs(cos_obliquity) - impact_parameter * sin_obliquity
    y_start = outer_chord_half_length * sin_obliquity * sign_cos - impact_parameter * cos_obliquity
    x_stop = outer_chord_half_length * abs(cos_obliquity) - impact_parameter * sin_obliquity
    y_stop = -outer_chord_half_length * sin_obliquity * sign_cos - impact_parameter * cos_obliquity

    x_limb_start = -limb_chord_half_length * abs(cos_obliquity) - impact_parameter * sin_obliquity
    y_limb_start = limb_chord_half_length * sin_obliquity * sign_cos - impact_parameter * cos_obliquity
    x_limb_stop = limb_chord_half_length * abs(cos_obliquity) - impact_parameter * sin_obliquity
    y_limb_stop = -limb_chord_half_length * sin_obliquity * sign_cos - impact_parameter * cos_obliquity

    if abs(x_stop - x_start) >= abs(y_stop - y_start):
        point_a = (x_limb_start, y_limb_start)
        point_b = (x_limb_stop, y_limb_stop)
    else:
        point_a = (x_limb_stop, y_limb_stop)
        point_b = (x_limb_start, y_limb_start)

    x_middle, y_middle = generate_grid_on_secant(point_a, point_b, n - 2).T
    x_trajectory = with_endpoints(x_start, x_middle, x_stop)
    y_trajectory = with_endpoints(y_start, y_middle, y_stop)

    return list(zip(x_trajectory, y_trajectory))


def prepare_star_flux(center_to_limb, cosmus, v_edge, dv=800.0, theta=0.0):
    """Precompute spectral quantities for disk-integrated stellar flux.

    Parameters
    ----------
    center_to_limb : array_like, shape (n_mu, n_wavelength)
        Specific intensity profiles sampled as a function of ``mu``.
    cosmus : array_like, shape (n_mu,)
        Cosines of the limb angle associated with ``center_to_limb``.
    v_edge : float
        Projected velocity at the stellar edge.
    dv : float, optional
        Velocity spacing of the wavelength grid.
    theta : float, optional
        Inclination angle of the stellar rotation axis.

    Returns
    -------
    dict
        Precomputed Fourier-domain intensity profiles, radial grid, and
        velocity metadata used by :func:`evaluate_transit`.
    """
    center_to_limb = np.asarray(center_to_limb)
    cosmus = np.asarray(cosmus)

    stellar_radii = np.sqrt(1.0 - cosmus**2)
    sort_index = np.argsort(stellar_radii)

    stellar_radii = stellar_radii[sort_index]
    center_to_limb = center_to_limb[sort_index]

    intensity_ffts = np.column_stack([rfft(profile) for profile in center_to_limb])
    n_wavelength = center_to_limb.shape[1]
    frequencies = -2.0j * np.pi * np.arange(intensity_ffts.shape[0]) / n_wavelength / dv

    return {
        "rffts": intensity_ffts,
        "sp_rs": stellar_radii,
        "freqs": frequencies,
        "N": n_wavelength,
        "v_edge": v_edge,
        "theta": theta,
        "dv": dv,
    }


def make_multi_res_grids(r_split=0.7, h_inner=0.01, h_outer=0.01):
    """Construct a two-resolution Cartesian grid over the stellar disk.

    The inner disk is sampled with spacing ``h_inner`` for ``r <= r_split``.
    The outer annulus is sampled with spacing ``h_outer`` for
    ``r_split < r <= 1``.

    Parameters
    ----------
    r_split : float, optional
        Radius separating the inner grid from the outer annulus.
    h_inner : float, optional
        Cartesian spacing for the inner grid.
    h_outer : float, optional
        Cartesian spacing for the outer annulus grid.

    Returns
    -------
    dict
        Coordinates, radii, masks, and spacings for the inner and outer grids.
    """
    x_inner = np.arange(-r_split, r_split + h_inner, h_inner)
    y_inner = np.arange(-r_split, r_split + h_inner, h_inner)
    x_outer = np.arange(-1.0, 1.0 + h_outer, h_outer)
    y_outer = np.arange(-1.0, 1.0 + h_outer, h_outer)

    x_inner_grid, y_inner_grid = np.meshgrid(x_inner, y_inner, indexing="ij")
    x_outer_grid, y_outer_grid = np.meshgrid(x_outer, y_outer, indexing="ij")

    r_inner_grid = np.sqrt(x_inner_grid**2 + y_inner_grid**2)
    r_outer_grid = np.sqrt(x_outer_grid**2 + y_outer_grid**2)

    return {
        "X_inner": x_inner_grid,
        "Y_inner": y_inner_grid,
        "R_inner": r_inner_grid,
        "mask_inner": r_inner_grid <= r_split,
        "X_outer": x_outer_grid,
        "Y_outer": y_outer_grid,
        "R_outer": r_outer_grid,
        "mask_ring": (r_outer_grid > r_split) & (r_outer_grid <= 1.0),
        "h_inner": h_inner,
        "h_outer": h_outer,
        "r_split": r_split,
    }


def evaluate_transit(precomp, grids, exoplanet=None, show_progress=True):
    """Evaluate the disk-integrated or planet-blocked stellar spectrum.

    Parameters
    ----------
    precomp : dict
        Output from :func:`prepare_star_flux`.
    grids : dict
        Output from :func:`make_multi_res_grids`.
    exoplanet : dict or None, optional
        Planet geometry. If provided, it must contain ``"x"``, ``"y"``, and
        ``"r"`` for the planet center and radius in stellar-radius units.
    show_progress : bool, optional
        Display progress bars for the star-only integration branch.

    Returns
    -------
    dict
        ``"sum_spectra"`` contains the normalized stellar spectrum. For the
        planet branch, this is the spectrum blocked by the planet. The
        ``"planet_error"`` entry gives the fractional area error of the
        planet mask estimate, or zero for the star-only branch.
    """
    rffts = precomp["rffts"]
    stellar_radii = precomp["sp_rs"]
    frequencies = precomp["freqs"]
    n_wavelength = precomp["N"]
    v_edge = precomp["v_edge"]
    theta = precomp["theta"]

    x_inner = grids["X_inner"]
    r_inner = grids["R_inner"]
    mask_inner = grids["mask_inner"]

    x_outer = grids["X_outer"]
    r_outer = grids["R_outer"]
    mask_ring = grids["mask_ring"]

    h_inner = grids["h_inner"]
    h_outer = grids["h_outer"]

    stellar_area = h_inner**2 * mask_inner.sum() + h_outer**2 * mask_ring.sum()

    def interpolate_intensity_fft(radius):
        """Linearly interpolate the precomputed FFTs at a disk radius."""
        index = np.searchsorted(stellar_radii, radius, side="right")
        index = np.clip(index, 1, len(stellar_radii) - 1)

        r_low = stellar_radii[index - 1]
        r_high = stellar_radii[index]
        weight_high = (radius - r_low) / (r_high - r_low)
        weight_low = 1.0 - weight_high

        return rffts[:, index - 1] * weight_low + rffts[:, index] * weight_high

    if exoplanet is None:
        output_fft = np.zeros_like(frequencies, dtype=np.complex128)
        velocity_factor = v_edge * np.cos(theta)

        def accumulate_grid_by_x_stripe(x_grid, r_grid, mask, spacing, output_fft):
            """Accumulate flux from one grid by reusing x-stripe Doppler factors."""
            iterator = range(x_grid.shape[0])
            if show_progress:
                iterator = tqdm(iterator)

            for i in iterator:
                row_mask = mask[i, :]
                if not np.any(row_mask):
                    continue

                first_valid_column = np.argmax(row_mask)
                x_value = x_grid[i, first_valid_column]
                doppler_factor = np.exp(frequencies * velocity_factor * x_value)

                for j in np.where(row_mask)[0]:
                    intensity_fft = interpolate_intensity_fft(r_grid[i, j])
                    output_fft += spacing**2 * doppler_factor * intensity_fft

            return output_fft

        output_fft = accumulate_grid_by_x_stripe(
            x_inner,
            r_inner,
            mask_inner,
            h_inner,
            output_fft,
        )
        output_fft = accumulate_grid_by_x_stripe(
            x_outer,
            r_outer,
            mask_ring,
            h_outer,
            output_fft,
        )

        spectrum = irfft(output_fft, n_wavelength) / stellar_area
        return {"sum_spectra": spectrum, "planet_error": 0.0}

    x_planet = exoplanet["x"]
    y_planet = exoplanet["y"]
    r_planet = exoplanet["r"]

    planet_mask_inner = (x_inner - x_planet) ** 2 + (grids["Y_inner"] - y_planet) ** 2 < r_planet**2
    planet_mask_outer = (x_outer - x_planet) ** 2 + (grids["Y_outer"] - y_planet) ** 2 < r_planet**2

    block_mask_inner = mask_inner & planet_mask_inner
    block_mask_outer = mask_ring & planet_mask_outer

    sampled_planet_area = h_inner**2 * block_mask_inner.sum() + h_outer**2 * block_mask_outer.sum()
    true_planet_area = np.pi * r_planet**2
    planet_error = abs(true_planet_area - sampled_planet_area) / true_planet_area

    def accumulate_masked_grid(x_grid, r_grid, mask, spacing, output_fft):
        """Accumulate Fourier-domain intensity over the planet-occulted mask."""
        if not np.any(mask):
            return output_fft

        x_values = x_grid[mask]
        radii = r_grid[mask]

        indices = np.searchsorted(stellar_radii, radii, side="right")
        indices = np.clip(indices, 1, len(stellar_radii) - 1)

        r_low = stellar_radii[indices - 1]
        r_high = stellar_radii[indices]
        weight_high = (radii - r_low) / (r_high - r_low)
        weight_low = 1.0 - weight_high

        velocities = v_edge * np.cos(theta) * x_values
        doppler_weights = np.exp(np.outer(frequencies, velocities))
        interpolated_ffts = rffts[:, indices - 1] * weight_low + rffts[:, indices] * weight_high

        output_fft += spacing**2 * np.sum(doppler_weights * interpolated_ffts, axis=1)
        return output_fft

    blocked_fft = np.zeros_like(frequencies, dtype=np.complex128)
    blocked_fft = accumulate_masked_grid(x_inner, r_inner, block_mask_inner, h_inner, blocked_fft)
    blocked_fft = accumulate_masked_grid(x_outer, r_outer, block_mask_outer, h_outer, blocked_fft)

    blocked_spectrum = irfft(blocked_fft, n_wavelength) / stellar_area
    return {"sum_spectra": blocked_spectrum, "planet_error": planet_error}


def transit_simulation_obl_impact_par(
    clv_data,
    grid,
    cosmus,
    wv,
    obl,
    yp,
    r,
    rot=1e4,
    n_step=32,
    theta=0.0,
    dv=800,
    SNR=1e8,
    xy_step=0.01,
    wv_orig=None,
    precomputed_for_star_flux=None,
    star_spectra=None,
    planet_points=None,
):
    """Simulate a time series of planet-blocked spectra along a transit chord.

    Parameters
    ----------
    clv_data : array_like, shape (n_mu, n_wavelength)
        Center-to-limb intensity profiles.
    grid : dict
        Spatial grid returned by :func:`make_multi_res_grids`.
    cosmus : array_like, shape (n_mu,)
        Limb-angle cosine values associated with ``clv_data``.
    wv : array_like, shape (n_wavelength,)
        Target wavelength grid.
    obl : float
        Projected obliquity angle in radians.
    yp : float
        Transit impact parameter.
    r : float
        Planet radius in stellar-radius units.
    rot : float, optional
        Projected velocity at the stellar edge.
    n_step : int, optional
        Number of trajectory points.
    theta : float, optional
        Inclination angle of the stellar rotation axis.
    dv : float, optional
        Velocity spacing used by :func:`prepare_star_flux`.
    SNR : float, optional
        Signal-to-noise ratio used to set the Gaussian noise level.
    xy_step : float, optional
        Retained for backward compatibility with older notebooks.
    wv_orig : array_like or None, optional
        Original wavelength grid of the simulated spectrum. If omitted, ``wv``
        is used.
    precomputed_for_star_flux : dict or None, optional
        Precomputed Fourier-domain stellar quantities.
    star_spectra : array_like or None, optional
        Precomputed disk-integrated stellar spectrum.
    planet_points : sequence[tuple[float, float]] or None, optional
        Custom planet trajectory. If omitted, the trajectory is generated from
        ``obl`` and ``yp``.

    Returns
    -------
    tuple
        ``planet_trans_spect`` is the simulated spectral time series with shape
        ``(n_step, len(wv))``. ``planet_error`` contains the fractional planet
        area error at each step. ``distance_from_zero`` gives the projected
        planet-center distance from the stellar center at each step.
    """
    del xy_step  # Kept in the signature for notebook compatibility.

    rng = np.random.default_rng()
    taper = windows.tukey(len(wv), 0.001)
    noise_std = np.sqrt(np.var(clv_data[0]) / SNR**2)

    trajectory = planet_points if planet_points is not None else planet_path(obl, yp, n=n_step)
    wv_orig = np.copy(wv) if wv_orig is None else wv_orig

    x_trajectory, y_trajectory = zip(*trajectory)

    if precomputed_for_star_flux is None:
        precomputed = prepare_star_flux(clv_data, cosmus, rot, dv=dv, theta=theta)
    else:
        precomputed = precomputed_for_star_flux

    if star_spectra is None:
        stellar_spectrum = evaluate_transit(precomputed, grid, None)["sum_spectra"]
    else:
        stellar_spectrum = star_spectra

    planet_trans_spect = np.zeros((len(x_trajectory), len(wv)))
    distance_from_zero = np.zeros(len(x_trajectory))
    planet_error = []

    for i, (x_value, y_value) in enumerate(zip(x_trajectory, y_trajectory)):
        transit_result = evaluate_transit(
            precomputed,
            grid,
            {"x": x_value, "y": y_value, "r": r},
        )
        delta_spectrum = stellar_spectrum - transit_result["sum_spectra"]
        noisy_spectrum = resample_spectrum(wv, wv_orig, delta_spectrum)
        noisy_spectrum += noise_std * rng.normal(size=len(wv))

        continuum_level = np.percentile(noisy_spectrum, 99.7)
        planet_trans_spect[i] = (noisy_spectrum - continuum_level) * taper

        planet_error.append(transit_result["planet_error"])
        distance_from_zero[i] = np.sqrt(x_value**2 + y_value**2)

    return planet_trans_spect, planet_error, distance_from_zero
