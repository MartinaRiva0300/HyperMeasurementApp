"""Extra hot-pixel correction from a captured background frame.

The camera already corrects the pixels in its factory defect table (on board,
DefectCorrectStaticEnable + DefectCorrectionMode=Average). This module finds the
ADDITIONAL hot pixels still visible in a background (dark) frame and replaces
them in every frame with the mean of their non-hot neighbours, so the pixels
corrected overall are the union of the factory map and this map.

Detection: a pixel is hot when it exceeds the MEDIAN of its 5x5 neighbourhood by
more than k robust standard deviations. Comparing with the local median (not the
global mean) keeps vignetting, gradients or stray light in the background from
being flagged; the noise level is the MAD of the residuals over the whole frame.
"""
from __future__ import annotations

import numpy as np

DEFAULT_K_SIGMA = 6.0
MEDIAN_SIZE = 5


def find_hot_pixels(background, k_sigma: float = DEFAULT_K_SIGMA,
                    size: int = MEDIAN_SIZE) -> np.ndarray:
    """(h, w) bool mask: True where background - local median > k_sigma * sigma,
    sigma = 1.4826 * MAD of those residuals (robust to the hot pixels themselves).
    """
    from scipy.ndimage import median_filter

    bg = np.asarray(background, dtype=np.float32)
    residual = bg - median_filter(bg, size=size, mode="reflect")
    mad = float(np.median(np.abs(residual - np.median(residual))))
    sigma = 1.4826 * mad
    if sigma <= 0:                      # very quiet / quantised frame
        sigma = float(np.std(residual))
    sigma = max(sigma, 1.0)             # never below one count
    return residual > float(k_sigma) * sigma


class HotPixelCorrector:
    """Precomputed replacement of the pixels in `mask` by the mean of their
    valid neighbours: the 8 nearest ones when at least one is not hot, otherwise
    the 5x5 ring (so small clusters are filled too). Applying it costs a few
    indexed reads per hot pixel."""

    def __init__(self, mask: np.ndarray) -> None:
        mask = np.asarray(mask, dtype=bool)
        self.shape = mask.shape
        h, w = mask.shape
        rows, cols = np.nonzero(mask)
        offsets = [(dr, dc) for dr in range(-2, 3) for dc in range(-2, 3)
                   if (dr, dc) != (0, 0)]
        dr = np.array([o[0] for o in offsets])
        dc = np.array([o[1] for o in offsets])
        r = rows[:, None] + dr[None, :]
        c = cols[:, None] + dc[None, :]
        inside = (r >= 0) & (r < h) & (c >= 0) & (c < w)
        r = np.clip(r, 0, h - 1)
        c = np.clip(c, 0, w - 1)
        valid = inside & ~mask[r, c]
        use = valid & (np.maximum(np.abs(dr), np.abs(dc)) == 1)[None, :]
        none_near = ~use.any(axis=1)
        use[none_near] = valid[none_near]
        weights = use.astype(np.float32)
        total = weights.sum(axis=1)
        ok = total > 0                  # pixels with no valid neighbour are left as is
        weights[ok] /= total[ok, None]
        self.rows, self.cols = rows[ok], cols[ok]
        self.nb_r, self.nb_c, self.weights = r[ok], c[ok], weights[ok]

    @property
    def count(self) -> int:
        return int(self.rows.size)

    def coordinates(self) -> np.ndarray:
        """(n, 2) int array of the corrected pixels' (row, col)."""
        return np.stack([self.rows, self.cols], axis=1)

    def apply(self, frame: np.ndarray) -> np.ndarray:
        """Corrected COPY of `frame` (same dtype); unchanged if shapes differ."""
        if frame is None or frame.shape != self.shape or self.count == 0:
            return frame
        values = (frame[self.nb_r, self.nb_c].astype(np.float32)
                  * self.weights).sum(axis=1)
        out = frame.copy()
        if np.issubdtype(out.dtype, np.integer):
            info = np.iinfo(out.dtype)
            values = np.clip(np.rint(values), info.min, info.max)
        out[self.rows, self.cols] = values.astype(out.dtype)
        return out
