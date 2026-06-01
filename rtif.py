#!/usr/bin/env python3
"""
realtime_inference_mediapipe.py
───────────────────────────────────────────────────────────────────────────────
ISL Real-Time Inference  ·  EfficientNetB0 + BiLSTM + MediaPipe Hand Gate

WHY THIS EXISTS
───────────────
The BiLSTM was trained only on signed videos — there is no "background/idle"
class. It will always output SOME sign with SOME confidence, causing false
positives whenever someone appears on camera. This script prevents that with
three stacked guards:

  Guard 1  MediaPipe Hands    — compute velocity; skip prediction if no hands
  Guard 2  Buffer coverage    — at least MIN_HAND_FRAMES of 30 slots need hands
  Guard 3  Entropy + confidence — uncertain softmax outputs are suppressed

INSTALL
───────
  pip install mediapipe
  python realtime_inference_mediapipe.py
"""

import os, cv2, time
import numpy as np
import tensorflow as tf
import mediapipe as mp
from collections import deque
from tensorflow.keras.applications.efficientnet import preprocess_input

# ─────────────────────────────────────────────────────────────────────────────
# PATHS — edit these to match your setup
# ─────────────────────────────────────────────────────────────────────────────
MODEL_PATH   = r"D:\Projects\Github\New folder\model_outputs\best_effnet_bilstm.h5"
CLASSES_PATH = r"D:\Projects\Github\New folder\model_outputs\classes.npy"

# ─────────────────────────────────────────────────────────────────────────────
# CONSTANTS
# ─────────────────────────────────────────────────────────────────────────────
SEQUENCE_LENGTH = 30
IMAGE_SIZE      = (224, 224)
CAMERA_INDEX    = 0

# ── Thresholds — tune these to your environment ───────────────────────────────
CONF_THRESHOLD       = 0.65   # min softmax probability to display a prediction
ENTROPY_THRESHOLD    = 3.0    # max Shannon entropy (ln(50) ≈ 3.91 = fully uniform)
MIN_HAND_FRAMES      = 15     # of the last 30 buffer entries, need this many hand-present frames
MOTION_THRESHOLD     = 0.005  # normalised centroid velocity; set 0.0 to allow static signs
NO_HAND_STREAK_RESET = 10     # consecutive no-hand frames before resetting the display

# ── MediaPipe confidence ──────────────────────────────────────────────────────
MP_DETECT_CONF = 0.70
MP_TRACK_CONF  = 0.60

# ─────────────────────────────────────────────────────────────────────────────
# LOAD ASSETS
# ─────────────────────────────────────────────────────────────────────────────
if not os.path.exists(CLASSES_PATH):
    raise FileNotFoundError(f"classes.npy not found at: {CLASSES_PATH}")

CLASSES = np.load(CLASSES_PATH, allow_pickle=True)
print(f"Loaded {len(CLASSES)} classes.")

print("Loading TF models …")
feature_extractor = tf.keras.applications.EfficientNetB0(
    weights='imagenet', include_top=False, pooling='avg'
)
classifier = tf.keras.models.load_model(MODEL_PATH)
print("TF models ready.\n")

# ─────────────────────────────────────────────────────────────────────────────
# MEDIAPIPE SETUP
# ─────────────────────────────────────────────────────────────────────────────
mp_hands = mp.solutions.hands
mp_draw  = mp.solutions.drawing_utils
mp_style = mp.solutions.drawing_styles

hands_det = mp_hands.Hands(
    static_image_mode        = False,
    max_num_hands            = 2,
    min_detection_confidence = MP_DETECT_CONF,
    min_tracking_confidence  = MP_TRACK_CONF,
)

# ─────────────────────────────────────────────────────────────────────────────
# CAMERA
# ─────────────────────────────────────────────────────────────────────────────
def open_camera(index=0, warmup=10):
    cap = cv2.VideoCapture(index)
    if not cap.isOpened():
        return None
    time.sleep(0.5)
    for _ in range(warmup):
        cap.read()
    ret, frame = cap.read()
    if not ret or frame is None:
        cap.release()
        return None
    h, w = frame.shape[:2]
    print(f"Camera {index} ready  ({w}×{h})")
    return cap

cap = open_camera(CAMERA_INDEX)
if cap is None:
    raise SystemExit("[ERROR] Could not open camera.")

# ─────────────────────────────────────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────────────────────────────────────
def compute_entropy(probs: np.ndarray) -> float:
    """Shannon entropy of a probability vector. Higher = more uncertain."""
    p = np.clip(probs, 1e-9, 1.0)
    return float(-np.sum(p * np.log(p)))

def hand_centroid(hand_landmarks) -> np.ndarray:
    """Mean (x, y) of all 21 MediaPipe landmarks, normalised to [0, 1]."""
    pts = np.array([[lm.x, lm.y] for lm in hand_landmarks.landmark])
    return pts.mean(axis=0)

# ─────────────────────────────────────────────────────────────────────────────
# RUNTIME STATE
# ─────────────────────────────────────────────────────────────────────────────
feature_buffer = deque(maxlen=SEQUENCE_LENGTH)   # (1280,) EfficientNet vectors
hand_mask      = deque(maxlen=SEQUENCE_LENGTH)   # 1 = hand visible, 0 = absent
motion_buf     = deque(maxlen=SEQUENCE_LENGTH)   # normalised velocity per frame

prev_centroid  = None    # for computing inter-frame velocity
no_hand_streak = 0       # consecutive frames with no hands

# Display state
current_sign = "Waiting for hands …"
sign_color   = (100, 100, 100)
conf_val     = 0.0
ent_val      = 0.0

# ─────────────────────────────────────────────────────────────────────────────
# MAIN LOOP
# ─────────────────────────────────────────────────────────────────────────────
print("Running — press  q  to quit.\n")

while True:
    ret, raw_frame = cap.read()
    if not ret or raw_frame is None:
        continue

    display = cv2.flip(raw_frame, 1)         # mirror for natural feel
    rgb     = cv2.cvtColor(display, cv2.COLOR_BGR2RGB)

    # ── Guard 1 : MediaPipe hand detection ───────────────────────────────────
    mp_res       = hands_det.process(rgb)
    hand_present = mp_res.multi_hand_landmarks is not None

    # ── Velocity computation (Guard 2 motion part) ───────────────────────────
    velocity = 0.0
    if hand_present:
        first_hand = mp_res.multi_hand_landmarks[0]
        centroid   = hand_centroid(first_hand)

        if prev_centroid is not None:
            velocity = float(np.linalg.norm(centroid - prev_centroid))
        prev_centroid = centroid

        # Draw skeleton overlay on all detected hands
        for hlm in mp_res.multi_hand_landmarks:
            mp_draw.draw_landmarks(
                display, hlm, mp_hands.HAND_CONNECTIONS,
                mp_style.get_default_hand_landmarks_style(),
                mp_style.get_default_hand_connections_style(),
            )
        no_hand_streak = 0

    else:
        prev_centroid   = None
        no_hand_streak += 1

    # Log per-frame presence and motion
    hand_mask.append(1 if hand_present else 0)
    motion_buf.append(velocity)

    # ── EfficientNet feature extraction (every frame) ────────────────────────
    # We always extract features to keep the buffer temporally coherent.
    # The guards below decide whether to use them for a prediction.
    img_r     = cv2.resize(rgb, IMAGE_SIZE)
    img_batch = preprocess_input(
        np.expand_dims(img_r.astype(np.float32), axis=0)
    )
    feat = feature_extractor.predict(img_batch, verbose=0)
    feature_buffer.append(feat[0])

    # ── Reset display if hands absent too long ────────────────────────────────
    if no_hand_streak >= NO_HAND_STREAK_RESET:
        current_sign = "No sign detected"
        sign_color   = (80, 80, 80)
        conf_val     = 0.0
        ent_val      = 0.0

    # ── Compute guard values ──────────────────────────────────────────────────
    hand_in_buf  = int(sum(hand_mask))
    avg_motion   = float(np.mean(motion_buf)) if motion_buf else 0.0
    buf_full     = len(feature_buffer) == SEQUENCE_LENGTH

    guard_hands  = hand_present and (hand_in_buf >= MIN_HAND_FRAMES)
    guard_motion = avg_motion >= MOTION_THRESHOLD

    # ── Prediction (all guards must pass) ────────────────────────────────────
    if buf_full and guard_hands and guard_motion:
        seq   = np.expand_dims(np.array(feature_buffer), axis=0)
        probs = classifier.predict(seq, verbose=0)[0]
        ent   = compute_entropy(probs)
        idx   = int(np.argmax(probs))
        conf  = float(probs[idx])

        ent_val  = ent
        conf_val = conf

        # Guard 3 : entropy + confidence gate
        if conf >= CONF_THRESHOLD and ent <= ENTROPY_THRESHOLD:
            current_sign = str(CLASSES[idx])
            sign_color   = (0, 255, 80)        # green  → confident prediction
        else:
            current_sign = "Uncertain …"
            sign_color   = (0, 165, 255)       # orange → guards passed but weak output

    # ── Draw HUD overlay ─────────────────────────────────────────────────────
    # Semi-transparent dark banner
    overlay = display.copy()
    cv2.rectangle(overlay, (0, 0), (display.shape[1], 115), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.55, display, 0.45, 0, display)

    # Sign prediction (large)
    cv2.putText(display, f"SIGN: {current_sign}",
                (10, 46), cv2.FONT_HERSHEY_SIMPLEX, 1.1, sign_color, 2)

    # Stats row
    stats = (
        f"CONF: {conf_val*100:.1f}%  |  "
        f"Entropy: {ent_val:.2f}/{ENTROPY_THRESHOLD:.1f}  |  "
        f"Motion: {avg_motion:.4f}  |  "
        f"buf: {len(feature_buffer)}/{SEQUENCE_LENGTH}  |  "
        f"hands: {hand_in_buf}/{SEQUENCE_LENGTH}"
    )
    cv2.putText(display, stats,
                (10, 82), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (200, 200, 200), 1)

    # Hand-present indicator dot (top-right)
    dot_col = (0, 220, 0) if hand_present else (0, 0, 200)
    cv2.circle(display, (display.shape[1] - 22, 22), 10, dot_col, -1)

    cv2.imshow("ISL Recognition  [q = quit]", display)
    if cv2.waitKey(10) & 0xFF == ord('q'):
        print("Quit.")
        break

# ─────────────────────────────────────────────────────────────────────────────
cap.release()
cv2.destroyAllWindows()
hands_det.close()
print("Done.")