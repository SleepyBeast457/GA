# ═══════════════════════════════════════════════════════════════════════════════
# inference/realtime.py
# Purpose : Live webcam ISL recognition with MediaPipe 3-guard false-positive filter.
# Part of : ISL Recognition Pipeline  (EfficientNet + BiLSTM + GA)
# ═══════════════════════════════════════════════════════════════════════════════
"""
Three-guard false-positive suppression system
---------------------------------------------
The BiLSTM has no "background/idle" class — it always predicts *some* sign.
Three stacked guards prevent spurious predictions when no signing is happening:

    Guard 1  MediaPipe Hands
             Skip prediction if no hands are detected in the current frame.

    Guard 2  Buffer coverage + motion
             At least MIN_HAND_FRAMES of the last SEQUENCE_LENGTH buffer slots
             must contain frames where hands were visible, AND the average
             hand-centroid velocity must exceed MOTION_THRESHOLD.

    Guard 3  Confidence + entropy gate
             The softmax output must be both confident (≥ CONF_THRESHOLD) and
             sharp (entropy ≤ ENTROPY_THRESHOLD).  A flat, uncertain softmax
             has high entropy and is rejected.

HUD elements
------------
*  Large text: predicted sign + confidence
*  Stats row: conf / entropy / motion / buffer fill / hand frame count
*  Green / orange / grey dot (top-right): hand-detection indicator
*  Hand skeleton drawn by MediaPipe on every detected hand

Press  q  to quit.
"""

from __future__ import annotations

import time
from collections import deque

import cv2
import numpy as np
import mediapipe as mp
import tensorflow as tf
from tensorflow.keras.applications import EfficientNetB0
from tensorflow.keras.applications.efficientnet import preprocess_input

from config import (
    IMAGE_SIZE, SEQUENCE_LENGTH,
    MODEL_H5_PATH, CLASSES_NPY_PATH,
    CONF_THRESHOLD, ENTROPY_THRESHOLD,
    MIN_HAND_FRAMES, MOTION_THRESHOLD, NO_HAND_STREAK_RESET,
    MP_DETECT_CONF, MP_TRACK_CONF,
)


# ── Entropy helper ────────────────────────────────────────────────────────────

def shannon_entropy(probs: np.ndarray) -> float:
    """
    Compute the Shannon entropy of a probability vector.

    Higher entropy means a more uniform (uncertain) distribution.
    A perfectly sharp prediction (one class = 1.0) has entropy = 0.
    A fully uniform 50-class distribution has entropy = ln(50) ≈ 3.91.

    Args:
        probs: 1-D array of non-negative probabilities summing to ~1.

    Returns:
        Entropy value as a non-negative float.
    """
    p = np.clip(probs, 1e-9, 1.0)
    return float(-np.sum(p * np.log(p)))


# ── Hand centroid ─────────────────────────────────────────────────────────────

def hand_centroid(hand_landmarks) -> np.ndarray:
    """
    Compute the mean (x, y) position of all 21 MediaPipe hand landmarks.

    Coordinates are normalised to [0, 1] by MediaPipe.

    Args:
        hand_landmarks: A ``mediapipe.framework.formats.landmark_pb2.NormalizedLandmarkList``.

    Returns:
        1-D float array [mean_x, mean_y].
    """
    pts = np.array([[lm.x, lm.y] for lm in hand_landmarks.landmark])
    return pts.mean(axis=0)


# ── Camera helpers ────────────────────────────────────────────────────────────

def open_camera(index: int = 0, warmup_frames: int = 10) -> cv2.VideoCapture | None:
    """
    Open a camera device and discard a number of warm-up frames.

    Warm-up frames are discarded because the first frames from many webcam
    drivers are blank or have incorrect exposure.

    Args:
        index:         Camera device index to try.
        warmup_frames: Number of frames to read and discard before returning.

    Returns:
        Opened ``cv2.VideoCapture`` object, or ``None`` if opening failed.
    """
    cap = cv2.VideoCapture(index)
    if not cap.isOpened():
        return None

    time.sleep(0.5)   # allow driver to initialise

    for _ in range(warmup_frames):
        cap.read()

    ret, frame = cap.read()
    if not ret or frame is None or frame.size == 0:
        cap.release()
        return None

    h, w = frame.shape[:2]
    print(f"  ✓  Camera {index} ready  ({w} × {h})")
    return cap


def find_working_camera(max_index: int = 4) -> tuple[cv2.VideoCapture | None, int]:
    """
    Scan camera indices 0 … ``max_index`` and return the first that works.

    Args:
        max_index: Highest device index to try.

    Returns:
        (VideoCapture, index) or (None, -1) if none found.
    """
    for idx in range(max_index + 1):
        print(f"  Trying camera index {idx} …")
        cap = open_camera(idx)
        if cap is not None:
            return cap, idx
    return None, -1


# ── Main realtime inference loop ──────────────────────────────────────────────

def run_realtime() -> None:
    """
    Start the live webcam ISL recognition loop.

    Loads both models, opens the first working camera, and runs the
    three-guard inference loop until the user presses  q.

    Raises:
        FileNotFoundError: If the trained model or class labels are missing.
        SystemExit: If no working camera is found.
    """
    # ── Validate model files ──────────────────────────────────────────────────
    if not MODEL_H5_PATH.exists():
        raise FileNotFoundError(
            f"Trained model not found: {MODEL_H5_PATH}\n"
            "Run 06_train_final.py first."
        )
    if not CLASSES_NPY_PATH.exists():
        raise FileNotFoundError(
            f"Class labels not found: {CLASSES_NPY_PATH}\n"
            "Run 06_train_final.py first."
        )

    # ── Load labels ───────────────────────────────────────────────────────────
    classes = np.load(str(CLASSES_NPY_PATH), allow_pickle=True)
    print(f"  Loaded {len(classes)} class labels.")

    # ── Load models ───────────────────────────────────────────────────────────
    print("\n  Loading models (this may take a moment) …")
    feature_extractor = EfficientNetB0(
        weights="imagenet", include_top=False, pooling="avg"
    )
    feature_extractor.trainable = False

    classifier = tf.keras.models.load_model(str(MODEL_H5_PATH))
    print("  Models ready.\n")

    # ── MediaPipe Hands setup ─────────────────────────────────────────────────
    mp_hands  = mp.solutions.hands
    mp_draw   = mp.solutions.drawing_utils
    mp_styles = mp.solutions.drawing_styles

    hands_detector = mp_hands.Hands(
        static_image_mode        = False,
        max_num_hands            = 2,
        min_detection_confidence = MP_DETECT_CONF,
        min_tracking_confidence  = MP_TRACK_CONF,
    )

    # ── Open webcam ───────────────────────────────────────────────────────────
    cap, cam_idx = find_working_camera()
    if cap is None:
        print("\n[ERROR] No working camera found.")
        print("  1. Close apps using the webcam (Teams, browser, OBS …)")
        print("  2. Unplug and re-plug the camera.")
        print("  3. Verify it works in the Windows Camera app.")
        raise SystemExit(1)

    # ── Runtime state ─────────────────────────────────────────────────────────
    feature_buffer = deque(maxlen=SEQUENCE_LENGTH)  # (1280,) vectors
    hand_mask      = deque(maxlen=SEQUENCE_LENGTH)  # 1 = hand present, 0 = absent
    motion_buf     = deque(maxlen=SEQUENCE_LENGTH)  # normalised velocity per frame
    prev_centroid  = None
    no_hand_streak = 0

    # Display state
    current_sign  = "Waiting for hands …"
    sign_color    = (100, 100, 100)
    conf_val      = 0.0
    ent_val       = 0.0
    avg_motion    = 0.0
    hand_in_buf   = 0
    guard_status  = "G1❌ G2❌ G3❌"   # shown in HUD when no prediction is made
    last_top5     = []           # top-5 class indices for optional display

    print(f"  Camera {cam_idx} started.  Press  q  to quit.\n")

    # ── Main loop ─────────────────────────────────────────────────────────────
    while True:
        ret, raw_frame = cap.read()
        if not ret or raw_frame is None:
            continue

        display = cv2.flip(raw_frame, 1)                        # mirror for natural feel
        rgb     = cv2.cvtColor(display, cv2.COLOR_BGR2RGB)

        # ── Guard 1: MediaPipe hand detection ─────────────────────────────────
        mp_result    = hands_detector.process(rgb)
        hand_present = mp_result.multi_hand_landmarks is not None

        # ── Velocity (part of Guard 2) ─────────────────────────────────────────
        velocity = 0.0
        if hand_present:
            first_hand = mp_result.multi_hand_landmarks[0]
            centroid   = hand_centroid(first_hand)

            if prev_centroid is not None:
                velocity = float(np.linalg.norm(centroid - prev_centroid))
            prev_centroid  = centroid
            no_hand_streak = 0

            # Draw skeleton overlay on all detected hands
            for hlm in mp_result.multi_hand_landmarks:
                mp_draw.draw_landmarks(
                    display, hlm, mp_hands.HAND_CONNECTIONS,
                    mp_styles.get_default_hand_landmarks_style(),
                    mp_styles.get_default_hand_connections_style(),
                )
        else:
            prev_centroid   = None
            no_hand_streak += 1

        hand_mask.append(1 if hand_present else 0)
        motion_buf.append(velocity)

        # ── EfficientNet feature extraction (every frame) ─────────────────────
        # Always extract to keep the temporal buffer coherent.
        img_resized  = cv2.resize(rgb, IMAGE_SIZE)
        img_batch    = preprocess_input(
            np.expand_dims(img_resized.astype(np.float32), axis=0)
        )
        feat = feature_extractor.predict(img_batch, verbose=0)
        feature_buffer.append(feat[0])   # (1280,)

        # ── Reset display if hands absent too long ────────────────────────────
        if no_hand_streak >= NO_HAND_STREAK_RESET:
            current_sign = "No sign detected"
            sign_color   = (80, 80, 80)
            conf_val     = 0.0
            ent_val      = 0.0

        # ── Guard 2: buffer coverage + motion ────────────────────────────────
        hand_in_buf  = int(sum(hand_mask))
        avg_motion   = float(np.mean(motion_buf)) if motion_buf else 0.0
        buf_full     = len(feature_buffer) == SEQUENCE_LENGTH

        guard1_ok = hand_present
        guard2_ok = buf_full and (hand_in_buf >= MIN_HAND_FRAMES) and (
            MOTION_THRESHOLD == 0.0 or avg_motion >= MOTION_THRESHOLD
        )

        # Build a live guard status string for the HUD
        g1 = "✅" if guard1_ok else "❌"
        g2 = "✅" if guard2_ok else "❌"

        # ── Prediction — Guard 1 + Guard 2 must pass ─────────────────────────
        if guard1_ok and guard2_ok:
            seq   = np.expand_dims(np.array(feature_buffer), axis=0)   # (1, 30, 1280)
            probs = classifier.predict(seq, verbose=0)[0]                # (num_classes,)
            ent   = shannon_entropy(probs)
            idx   = int(np.argmax(probs))
            conf  = float(probs[idx])

            ent_val  = ent
            conf_val = conf

            # ── Guard 3: confidence + entropy ─────────────────────────────────
            guard3_ok = (conf >= CONF_THRESHOLD) and (ent <= ENTROPY_THRESHOLD)
            g3 = "✅" if guard3_ok else "❌"
            guard_status = f"G1{g1} G2{g2} G3{g3}"

            if guard3_ok:
                current_sign = str(classes[idx])
                sign_color   = (0, 255, 80)    # green  → confident prediction
            else:
                # Show what the model is leaning towards, even if uncertain
                current_sign = f"? {classes[idx]}  (conf:{conf*100:.0f}% H:{ent:.2f})"
                sign_color   = (0, 165, 255)   # orange → uncertain
        else:
            g3 = "-"
            guard_status = f"G1{g1} G2{g2} G3{g3}"
            if not buf_full:
                guard_status += f"  (buf {len(feature_buffer)}/{SEQUENCE_LENGTH})"
            elif not guard1_ok:
                guard_status += "  no hand"
            elif not guard2_ok:
                guard_status += f"  hands:{hand_in_buf}/{MIN_HAND_FRAMES}"

        # ── Draw HUD ──────────────────────────────────────────────────────────
        # Semi-transparent dark banner at the top
        overlay = display.copy()
        cv2.rectangle(overlay, (0, 0), (display.shape[1], 130), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.55, display, 0.45, 0, display)

        # Sign prediction (large)
        cv2.putText(display, f"SIGN: {current_sign}",
                    (10, 42), cv2.FONT_HERSHEY_SIMPLEX, 1.0, sign_color, 2)

        # Guard status row
        cv2.putText(display, guard_status,
                    (10, 75), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (220, 180, 80), 1)

        # Stats row
        stats = (
            f"CONF: {conf_val * 100:.1f}%  |  "
            f"Entropy: {ent_val:.2f}/{ENTROPY_THRESHOLD:.1f}  |  "
            f"Motion: {avg_motion:.4f}  |  "
            f"hands: {hand_in_buf}/{MIN_HAND_FRAMES}  |  "
            f"buf: {len(feature_buffer)}/{SEQUENCE_LENGTH}"
        )
        cv2.putText(display, stats,
                    (10, 105), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (180, 180, 180), 1)

        # Controls reminder
        cv2.putText(display, "[q] quit",
                    (10, 125), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (120, 120, 120), 1)

        # Hand-present indicator dot (top-right corner)
        dot_col = (0, 220, 0) if hand_present else (0, 0, 200)
        cv2.circle(display, (display.shape[1] - 22, 22), 10, dot_col, -1)

        cv2.imshow("ISL Recognition  [q = quit]", display)

        if cv2.waitKey(10) & 0xFF == ord("q"):
            print("  Quit requested.")
            break

    # ── Cleanup ───────────────────────────────────────────────────────────────
    cap.release()
    cv2.destroyAllWindows()
    hands_detector.close()
    print("  Done.")
