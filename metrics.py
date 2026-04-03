"""
metrics.py
----------
Image quality metrics used to evaluate denoising performance.
All functions accept numpy float arrays (0-255 range).
"""

import numpy as np
from scipy.ndimage import laplace


def psnr(original: np.ndarray, denoised: np.ndarray) -> float:
    """
    Peak Signal-to-Noise Ratio (dB)
    --------------------------------
    Measures how close the denoised image is to the original in terms
    of pixel values. Calculated as 20 * log10(255 / sqrt(MSE)).

    Higher is better:
        > 35 dB  = excellent
        30-35 dB = good
        25-30 dB = fair
        < 25 dB  = noticeable degradation
    """
    mse = np.mean((original.astype(float) - denoised.astype(float)) ** 2)
    if mse == 0:
        return 100.0
    return float(20 * np.log10(255.0 / np.sqrt(mse)))


def ssim(a: np.ndarray, b: np.ndarray) -> float:
    """
    Structural Similarity Index (SSIM)
    -----------------------------------
    Measures how much of the structural information (edges, textures,
    patterns) survived the denoising process. Considers luminance,
    contrast, and structure simultaneously.

    Range 0 to 1 — closer to 1 is better:
        > 0.95 = excellent
        0.90-0.95 = good
        0.80-0.90 = fair
        < 0.80 = significant structure lost
    """
    C1, C2 = 6.5025, 58.5225
    f, g = a.astype(float), b.astype(float)
    mu1, mu2 = f.mean(), g.mean()
    s1 = f.std() ** 2
    s2 = g.std() ** 2
    s12 = ((f - mu1) * (g - mu2)).mean()
    val = ((2 * mu1 * mu2 + C1) * (2 * s12 + C2)) / \
          ((mu1 ** 2 + mu2 ** 2 + C1) * (s1 + s2 + C2))
    return float(np.clip(val, 0, 1))


def noise_reduction(original: np.ndarray, denoised: np.ndarray) -> float:
    """
    Noise Reduction Percentage
    ---------------------------
    Estimates how much noise variance was removed by comparing
    the standard deviation of pixel values before and after filtering.
    A lower std after filtering suggests less noise.

    Returns a percentage (0-100). Typical good range: 5-25%.
    """
    s1 = np.std(original.astype(float))
    s2 = np.std(denoised.astype(float))
    if s1 == 0:
        return 0.0
    return float(np.clip((s1 - s2) / s1 * 100, 0, 100))


def sharpness(image: np.ndarray) -> float:
    """
    Sharpness Score (Laplacian Variance)
    -------------------------------------
    Measures the amount of edge detail in the image by computing the
    variance of the Laplacian (second derivative). Used to compare
    how much edge crispness was retained after denoising.

    Higher = sharper / more detail present.
    """
    return float(np.var(laplace(image.astype(float))))


def sharpness_change(original: np.ndarray, denoised: np.ndarray) -> float:
    """
    Returns the % change in sharpness from original to denoised.
    Negative means the image was softened by the filter.
    """
    s_orig = sharpness(original)
    s_den  = sharpness(denoised)
    if s_orig == 0:
        return 0.0
    return float((s_den - s_orig) / s_orig * 100)
