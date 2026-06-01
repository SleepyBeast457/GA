#!/usr/bin/env python3
# ═══════════════════════════════════════════════════════════════════════════════
# 07_infer_realtime.py
# Purpose : STEP 7 — Live webcam ISL recognition with MediaPipe hand guards.
# Part of : ISL Recognition Pipeline  (EfficientNet + BiLSTM + GA)
# ═══════════════════════════════════════════════════════════════════════════════
"""
What this script does
---------------------
Opens the first working webcam, loads the trained EfficientNetB0 feature
extractor and BiLSTM classifier, and runs real-time ISL sign recognition
with three false-positive suppression guards:

    Guard 1  MediaPipe Hands detection
             Prediction is only attempted when at least one hand is visible.

    Guard 2  Buffer coverage + motion
             Of the last 30 buffer slots, at least MIN_HAND_FRAMES must
             contain hand-present frames, and the average centroid velocity
             must exceed MOTION_THRESHOLD (filters out static/idle poses).

    Guard 3  Confidence + entropy gate
             Softmax confidence must be ≥ CONF_THRESHOLD and Shannon entropy
             must be ≤ ENTROPY_THRESHOLD (filters out uncertain predictions).

HUD display
-----------
    SIGN: <predicted sign>
    CONF: xx.x%  |  H: x.xx/3.0  |  Motion: x.xxxx  |  buf: 30/30  |  hands: xx/30
    ● (top-right) — green if hand detected, red otherwise

Thresholds
----------
Tune CONF_THRESHOLD, ENTROPY_THRESHOLD, MIN_HAND_FRAMES, MOTION_THRESHOLD
in config.py to reduce false positives in your environment.

Run
---
    python 07_infer_realtime.py

Optional: run on a single video file instead of webcam:
    python 07_infer_realtime.py --video path/to/video.mp4

Prerequisites
-------------
    • Run 06_train_final.py to produce the trained model and classes.npy.
    • Python packages: tensorflow, opencv-python, mediapipe, numpy.
"""

import argparse
import sys
import os

sys.path.insert(0, os.path.dirname(__file__))


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="ISL Real-Time Recognition  (EfficientNet + BiLSTM + MediaPipe)"
    )
    parser.add_argument(
        "--video",
        type=str,
        default=None,
        help="Path to a video file for offline inference.  "
             "If omitted, the live webcam is used.",
    )
    return parser.parse_args()


def main() -> None:
    """Entry point: route to video-file inference or live webcam inference."""
    args = parse_args()

    if args.video is not None:
        # ── Single video file mode ────────────────────────────────────────────
        from inference.video import run_inference
        run_inference(args.video)
    else:
        # ── Live webcam mode ─────────────────────────────────────────────────
        from inference.realtime import run_realtime
        run_realtime()


if __name__ == "__main__":
    main()
