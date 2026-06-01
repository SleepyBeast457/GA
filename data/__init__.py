# ═══════════════════════════════════════════════════════════════════════════════
# data/__init__.py
# Part of : ISL Recognition Pipeline  (EfficientNet + BiLSTM + GA)
# ═══════════════════════════════════════════════════════════════════════════════
"""
data package — dataset loading, augmentation, feature extraction, and EDA.

Submodules
----------
augmentation : Pure spatial-augmentation functions.
exploration  : EDA plots and dataset statistics.
extraction   : EfficientNetB0 feature extraction from raw video files.
loader       : Load pre-extracted .npy files into train/val/test arrays.
"""

from data.augmentation import augment_frames, get_all_augmentations
from data.loader       import get_all_splits, load_split

__all__ = [
    "augment_frames",
    "get_all_augmentations",
    "get_all_splits",
    "load_split",
]
