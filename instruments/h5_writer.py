"""HDF5 helpers shared by the measurement save path.

The Measure tab writes its results as the two MATLAB-compatible HDF5 files
directly (see ui/measure_panel.py); this module just provides two small helpers
those writers reuse:

  - ``_require_h5py`` -- lazy h5py import with a clear error if it's missing;
  - ``_set_attrs``   -- coerce a flat dict into HDF5 attributes.

``h5py`` is imported lazily so the rest of the app still runs without it.
"""
from __future__ import annotations

import json

import numpy as np


def _require_h5py():
    try:
        import h5py
    except Exception as exc:  # noqa: BLE001
        raise RuntimeError(
            "Reading/writing HDF5 needs the 'h5py' package (pip install h5py)."
        ) from exc
    return h5py


def _set_attrs(node, mapping) -> None:
    """Write a flat dict as HDF5 attributes, coercing what h5py cannot store.

    Nested dicts / lists of dicts / None have no attribute representation, so
    they are JSON-encoded rather than dropped. Anything h5py still refuses
    (lists of strings, mixed/ragged lists, arrays too big for an attribute)
    falls back to JSON text too, so one odd setting can never abort a save."""
    for key, value in (mapping or {}).items():
        key = str(key)
        try:
            if value is None:
                node.attrs[key] = "None"
            elif isinstance(value, (str, bytes, bool, int, float, np.generic)):
                node.attrs[key] = value
            elif isinstance(value, (list, tuple, np.ndarray)):
                arr = np.asarray(value)
                if arr.dtype.kind not in "biuf":     # strings/objects -> JSON
                    raise TypeError
                node.attrs[key] = arr
            else:
                raise TypeError
        except Exception:  # noqa: BLE001
            if isinstance(value, np.ndarray):
                value = value.tolist()
            node.attrs[key] = json.dumps(value, default=str)
