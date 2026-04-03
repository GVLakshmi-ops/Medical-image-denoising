"""
filters.py
----------
Three denoising filters used by the application.
Each function takes a float numpy array and returns a float numpy array.
"""

import numpy as np
from scipy.ndimage import gaussian_filter as _gauss
from scipy.ndimage import median_filter as _median


def gaussian(image: np.ndarray, sigma: float = 1.2) -> np.ndarray:
    """
    Gaussian Filter
    ---------------
    Smooths the image by replacing each pixel with a weighted average
    of its neighbourhood. Weights follow a Gaussian (bell-curve) shape
    centred on the pixel — closer neighbours contribute more.

    Good for:   Continuous random noise (electronic/thermal sensor noise).
    Trade-off:  Will slightly soften edges and fine detail.
    Parameter:  sigma=1.2  (increase for stronger smoothing)
    """
    return np.clip(_gauss(image.astype(float), sigma=sigma), 0, 255)


def median(image: np.ndarray, size: int = 3) -> np.ndarray:
    """
    Median Filter
    -------------
    Replaces each pixel with the median value of its 3x3 neighbourhood.
    Because the median is a middle value, isolated bright/dark spikes
    (salt-and-pepper pixels) are eliminated without blurring edges.

    Good for:   Salt-and-pepper noise, sensor defects, X-ray speckle.
    Trade-off:  Very light smoothing — edges stay crisp.
    Parameter:  size=3  (3x3 kernel)
    """
    return np.clip(_median(image.astype(float), size=size), 0, 255)


def salt_and_pepper(image: np.ndarray,
                    density: float = 0.05) -> np.ndarray:
    """
    Salt-and-Pepper Noise Remover
    ------------------------------
    First adds controlled salt-and-pepper noise to simulate sensor
    defects, then applies a 3x3 median pass to remove it.
    This demonstrates the full noise→denoise cycle clearly.

    Good for:   Showcasing noise removal on clean or lightly noisy images.
    Trade-off:  Two-step process — adds noise then removes it.
    Parameter:  density=0.05  (5% of pixels corrupted)
    """
    noisy = image.copy().astype(np.uint8)
    n_pixels = int(density * image.size)
    rows = np.random.randint(0, image.shape[0], n_pixels)
    cols = np.random.randint(0, image.shape[1], n_pixels)
    values = np.random.choice([0, 255], n_pixels)
    noisy[rows, cols] = values
    # Now remove it with median
    cleaned = _median(noisy.astype(float), size=3)
    return np.clip(cleaned, 0, 255)
