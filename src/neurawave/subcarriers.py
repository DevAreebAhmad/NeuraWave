"""Subcarrier layout of ESP32 CSI buffers (Module 2 FE-4).

With only the LLTF enabled, the 128-byte buffer holds 64 subcarriers in the order
0..31, -32..-1. We keep the 52 subcarriers -26..-1 and 1..26, dropping DC and the
guard bands.
"""
from __future__ import annotations

import numpy as np

LLTF_IQ_LEN = 128
PILOTS = (-21, -7, 7, 21)


def data_subcarriers(drop_pilots: bool = False) -> np.ndarray:
    return np.array([k for k in range(-26, 27)
                     if k != 0 and not (drop_pilots and k in PILOTS)])


def lltf_buffer_indices(drop_pilots: bool = False) -> np.ndarray:
    """Buffer positions of the kept subcarriers, in subcarrier order."""
    return np.array([k if k >= 0 else 64 + k for k in data_subcarriers(drop_pilots)])


def amplitudes(iq: np.ndarray, first_word_invalid: np.ndarray | None = None,
               drop_pilots: bool = False) -> np.ndarray:
    """CSI amplitude of the kept subcarriers.

    iq: (n_frames, >=128) int8 buffers. Only the leading LLTF part is used.
    first_word_invalid: optional per-frame flags; the first word covers
    subcarriers 0 and 1, so subcarrier 1 is copied from subcarrier 2.
    Returns (n_frames, 52) float32, or 48 columns with drop_pilots.
    """
    iq = np.atleast_2d(np.asarray(iq))
    if iq.shape[1] < LLTF_IQ_LEN:
        raise ValueError(f"expected at least {LLTF_IQ_LEN} I/Q bytes, got {iq.shape[1]}")
    v = iq[:, :LLTF_IQ_LEN].astype(np.float32).reshape(len(iq), 64, 2)
    amp = np.hypot(v[..., 0], v[..., 1])
    if first_word_invalid is not None:
        bad = np.asarray(first_word_invalid, dtype=bool)
        amp[bad, 1] = amp[bad, 2]
    return amp[:, lltf_buffer_indices(drop_pilots)]
