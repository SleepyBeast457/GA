# ═══════════════════════════════════════════════════════════════════════════════
# data/augmentation.py
# Purpose : Pure, reproducible spatial-augmentation functions for video frames.
# Part of : ISL Recognition Pipeline  (EfficientNet + BiLSTM + GA)
# ═══════════════════════════════════════════════════════════════════════════════
"""
All augmentation functions operate on a numpy frame sequence of shape
(T, H, W, 3) and return an array of the same shape.

Design principles
-----------------
* **Pure functions** — no global state, no random module imports.
* **Explicit RNG** — every function that needs randomness accepts a
  ``numpy.random.Generator`` so results are fully reproducible when
  the generator is seeded.
* **Augmentation variants** match the names used in config.py:
  ``"orig"`` | ``"flip"`` | ``"bright"`` | ``"crop"``
"""

from __future__ import annotations

import cv2
import numpy as np
from config import BRIGHT_ALPHA_RANGE, BRIGHT_BETA_RANGE, CROP_FRACTION


# ── Individual augmentation functions ────────────────────────────────────────

def _orig(frames: np.ndarray, **_) -> np.ndarray:
    """Return frames unchanged (identity augmentation)."""
    return frames


def _flip(frames: np.ndarray, **_) -> np.ndarray:
    """
    Horizontally mirror every frame.

    Horizontal flip mimics a signer performing a mirrored gesture and is
    the simplest augmentation for sign-language data.

    Args:
        frames: uint8 array of shape (T, H, W, 3).

    Returns:
        Horizontally flipped frame array of the same shape.
    """
    return np.array([cv2.flip(f, 1) for f in frames], dtype=frames.dtype)


def _bright(frames: np.ndarray, rng: np.random.Generator, **_) -> np.ndarray:
    """
    Apply a random brightness / contrast jitter to every frame in the sequence.

    The same alpha and beta are applied to all frames so temporal consistency
    is preserved — the lighting appears to change uniformly, not per-frame.

    Args:
        frames: uint8 array of shape (T, H, W, 3).
        rng:    Seeded numpy Generator (must be provided for reproducibility).

    Returns:
        Brightness-adjusted frame array of the same shape (clamped to [0, 255]).
    """
    alpha = float(rng.uniform(*BRIGHT_ALPHA_RANGE))   # contrast scale
    beta  = int(rng.integers(BRIGHT_BETA_RANGE[0], BRIGHT_BETA_RANGE[1]))  # brightness shift
    return np.array([cv2.convertScaleAbs(f, alpha=alpha, beta=beta) for f in frames],
                    dtype=frames.dtype)


def _crop(frames: np.ndarray, **_) -> np.ndarray:
    """
    Centre-crop each frame by CROP_FRACTION of its height/width, then resize
    back to the original spatial dimensions.

    This simulates a slight zoom-in, encouraging the model to be robust to
    partial-frame presentations of a sign.

    Args:
        frames: uint8 array of shape (T, H, W, 3).

    Returns:
        Cropped-and-resized frame array of the same shape.
    """
    h, w = frames.shape[1], frames.shape[2]
    margin = int(h * CROP_FRACTION)          # same margin for H and W

    cropped = frames[:, margin:h - margin, margin:w - margin, :]
    resized = np.array(
        [cv2.resize(f, (w, h), interpolation=cv2.INTER_LINEAR) for f in cropped],
        dtype=frames.dtype,
    )
    return resized


# ── Dispatch table ────────────────────────────────────────────────────────────

_AUGMENT_FNS = {
    "orig"  : _orig,
    "flip"  : _flip,
    "bright": _bright,
    "crop"  : _crop,
}


# ── Public API ────────────────────────────────────────────────────────────────

def augment_frames(
    frames  : np.ndarray,
    variant : str,
    rng     : np.random.Generator | None = None,
) -> np.ndarray:
    """
    Apply one named spatial augmentation to a frame sequence.

    Args:
        frames:  uint8 array of shape (T, H, W, 3).
        variant: Augmentation name — one of ``"orig"``, ``"flip"``,
                 ``"bright"``, ``"crop"``.
        rng:     Seeded ``numpy.random.Generator``.  Required when
                 ``variant == "bright"``; ignored otherwise.

    Returns:
        Augmented frame array of shape (T, H, W, 3).

    Raises:
        ValueError: If ``variant`` is not a recognised augmentation name.
        ValueError: If ``variant == "bright"`` and ``rng`` is ``None``.
    """
    if variant not in _AUGMENT_FNS:
        raise ValueError(
            f"Unknown augmentation variant '{variant}'. "
            f"Valid options: {list(_AUGMENT_FNS)}"
        )
    if variant == "bright" and rng is None:
        raise ValueError(
            "A seeded numpy.random.Generator must be supplied for the "
            "'bright' augmentation to ensure reproducibility."
        )
    return _AUGMENT_FNS[variant](frames, rng=rng)


def get_all_augmentations(
    frames : np.ndarray,
    variants: list[str],
    rng    : np.random.Generator,
) -> dict[str, np.ndarray]:
    """
    Compute multiple augmentation variants for the same frame sequence.

    Useful for visualisation (``03_visualise.py``) where you want to display
    all variants side-by-side.

    Args:
        frames:   uint8 array of shape (T, H, W, 3).
        variants: List of augmentation names to apply.
        rng:      Seeded Generator (shared across all variants).

    Returns:
        Dictionary mapping variant name → augmented frame array.
    """
    return {v: augment_frames(frames, v, rng=rng) for v in variants}
