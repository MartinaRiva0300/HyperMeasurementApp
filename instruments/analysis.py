"""
analysis.py -- hyperspectral cube analysis, ported from the hsiAnalysis MATLAB
suite (github.com/hyperpolimi/hsiAnalysis):

  - saturation_mask        : flag pixels that clipped anywhere in the scan
  - peak_wavelength_map    : per-pixel wavelength of the spectral maximum
  - peak_intensity_map     : per-pixel spectral maximum

All operate on a real spectral cube of shape (n_freq, h, w) and a 1-D
wavelength axis (n_freq,). Pure numpy.
"""
from __future__ import annotations

import numpy as np


def saturation_mask(datacube, sat_level):
    """(h, w) boolean: True where the pixel reached `sat_level` counts at ANY
    wedge position during the scan. `datacube` is the raw (n_pos, h, w) cube."""
    cube = np.asarray(datacube)
    if cube.ndim != 3:
        return None
    return np.any(cube >= float(sat_level), axis=0)


def peak_wavelength_map(cube, wavelengths):
    """(h, w) wavelength (same units as `wavelengths`) of the per-pixel max."""
    cube = np.asarray(cube, dtype=float)
    wl = np.asarray(wavelengths, dtype=float)
    idx = np.argmax(cube, axis=0)
    return wl[idx]


def peak_intensity_map(cube):
    """(h, w) per-pixel spectral maximum."""
    return np.max(np.asarray(cube, dtype=float), axis=0)
