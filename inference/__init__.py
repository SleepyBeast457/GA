# ═══════════════════════════════════════════════════════════════════════════════
# inference/__init__.py
# Part of : ISL Recognition Pipeline  (EfficientNet + BiLSTM + GA)
# ═══════════════════════════════════════════════════════════════════════════════
"""
inference package — sign prediction from video files or live webcam.

Submodules
----------
video    : Single-video file inference.
realtime : Live webcam inference with MediaPipe 3-guard false-positive filter.
"""

from inference.video import run_inference

__all__ = ["run_inference"]
