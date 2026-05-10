"""Short-time Fourier transform routines for velocity-shift scoring."""

import numpy as np
from scipy import linalg as la
from scipy import signal


# -----------------------------------------------------------------------------
# Routine 1: STFT data structure
# -----------------------------------------------------------------------------
def generate_data_structure(
    data,
    d_models=None,
    hop=2**6 // 4,
    nperseg=2**6,
    fs=None,
    fft_mode="onesided",
):
    """Build the STFT representation of data and optional model vectors.

    Parameters
    ----------
    data : array_like, shape (n_wavelength,)
        Input spectrum sampled on the working wavelength or velocity grid.
    d_models : array_like or None, shape (n_models, n_wavelength), optional
        Model spectra sampled on the same grid as ``data``. If omitted, only
        the observed STFT block is returned.
    hop : int, optional
        Number of samples between adjacent STFT windows.
    nperseg : int, optional
        Number of samples per STFT window.
    fs : float or None, optional
        Sampling frequency passed to ``scipy.signal.ShortTimeFFT``.
    fft_mode : str, optional
        FFT mode passed to ``scipy.signal.ShortTimeFFT``.

    Returns
    -------
    tuple
        ``(SFT, obs_block, model_block)``. ``model_block`` is ``None`` when
        ``d_models`` is not provided; otherwise it has shape
        ``(n_zeta, n_models, n_lambda)``.
    """
    window = signal.windows.hann(nperseg)
    sft = signal.ShortTimeFFT(
        win=window,
        hop=hop,
        fft_mode=fft_mode,
        mfft=nperseg,
        scale_to="psd",
        fs=fs,
    )

    obs_block = sft.stft(data)

    if d_models is None:
        return sft, obs_block, None

    model_block = np.full(
        (obs_block.shape[0], len(d_models), obs_block.shape[1]),
        np.nan,
        dtype=complex,
    )
    for model_index, model in enumerate(d_models):
        model_block[:, model_index, :] = sft.stft(model)

    return sft, obs_block, model_block

# -----------------------------------------------------------------------------
# Routine 2: principal-kernel reconstruction
# -----------------------------------------------------------------------------
def get_kernel(obs_block, model_block, nperseg, w, transform_back=True):
    """Estimate the STFT-domain kernel and optionally reconstruct it in real space.

    Parameters
    ----------
    obs_block : numpy.ndarray
        Complex STFT block of the observed data.
    model_block : numpy.ndarray
        Complex STFT block of the model terms.
    nperseg : int
        Number of samples per STFT window.
    w : float
        Scalar inverse-variance weight.
    transform_back : bool, optional
        If true, return a real-space reconstruction of the kernel. Otherwise,
        return the complex STFT coefficients and their uncertainties.

    Returns
    -------
    numpy.ndarray or tuple[numpy.ndarray, numpy.ndarray]
        Reconstructed kernel, or ``(kernel_coefficients, kernel_errors)``.
    """
    kernel_coefficients = np.zeros(model_block.shape[:2], dtype=complex)
    kernel_errors = np.zeros(model_block.shape[:2], dtype=complex)

    for zeta_index, block in enumerate(model_block):
        y = np.ascontiguousarray(obs_block[zeta_index, :])
        design_matrix = np.ascontiguousarray(block[:, :].T)
        hermitian = np.ascontiguousarray(np.conjugate(design_matrix.T))

        normal_matrix = np.ascontiguousarray(hermitian @ design_matrix * w)
        normal_matrix_inv = np.ascontiguousarray(np.linalg.inv(normal_matrix))

        kernel_coefficients[zeta_index, :] = np.ascontiguousarray(
            normal_matrix_inv @ (hermitian * w) @ y
        )
        kernel_errors[zeta_index, :] = np.sqrt(np.diag(normal_matrix_inv))

        if zeta_index != 0 and zeta_index != model_block.shape[0]:
            kernel_errors[zeta_index, :] *= np.sqrt(2.0)

    if not transform_back:
        return kernel_coefficients, kernel_errors

    reconstructed = np.zeros((nperseg, kernel_coefficients.shape[-1]))
    for component_index, coefficients in enumerate(kernel_coefficients.T):
        weights = 1.0 / kernel_errors[:, component_index] ** 2
        weights /= np.sum(weights)
        reconstructed[:, component_index] = np.fft.fftshift(
            np.fft.irfft(weights * coefficients, n=nperseg)
        )

    return reconstructed


# -----------------------------------------------------------------------------
# Routine 3: truncated SVD decomposition
# -----------------------------------------------------------------------------
def svd_decomposition(block, k):
    """Compute a truncated SVD for each matrix in a block of matrices.

    Parameters
    ----------
    block : numpy.ndarray, shape (n_blocks, m, n)
        Input matrices to decompose.
    k : int
        Number of singular components to keep.

    Returns
    -------
    tuple[numpy.ndarray, numpy.ndarray, numpy.ndarray]
        Left singular vectors, singular values, and right singular vectors for
        the first ``k`` components of each input matrix.
    """
    n_blocks, m, n = block.shape
    k = min(k, m, n)

    singular_dtype = np.float32 if block.dtype == np.complex64 else np.float64

    u_rec = np.empty((n_blocks, m, k), dtype=block.dtype)
    s_rec = np.empty((n_blocks, k), dtype=singular_dtype)
    vh_rec = np.empty((n_blocks, k, n), dtype=block.dtype)

    for block_index in range(n_blocks):
        u, singular_values, vh = la.svd(
            block[block_index],
            full_matrices=False,
            lapack_driver="gesdd",
            check_finite=False,
        )
        u_rec[block_index] = u[:, :k]
        s_rec[block_index] = singular_values[:k]
        vh_rec[block_index] = vh[:k, :]

    return u_rec, s_rec, vh_rec
