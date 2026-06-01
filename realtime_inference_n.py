import os
import cv2
import time
import numpy as np
import tensorflow as tf
from collections import deque
from tensorflow.keras.applications.efficientnet import preprocess_input

# ─── Configuration ────────────────────────────────────────────────────────────
MODEL_PATH      = r"D:\Projects\Github\New folder\model_outputs\best_effnet_bilstm.h5"
CLASSES_PATH    = r"D:\Projects\Github\New folder\model_outputs\classes.npy"
SEQUENCE_LENGTH = 30
IMAGE_SIZE      = (224, 224)

# ── Filtering thresholds (tune these to reduce false positives) ──────────────
CONF_THRESHOLD      = 0.60 # minimum softmax confidence to show a prediction
ENTROPY_THRESHOLD   = 3.0# max allowed entropy — high entropy = uncertain = ignore
#   Entropy of a uniform 50-class dist = ln(50) ≈ 3.91
#   A sharp, confident pred,ction has entropy close to 0
#   Idle/background frames tend to produce high-entropy (spread-out) outputs
#   Start at 2.5; lower it (e.g. 2.0) if you still see false positives

STABILITY_WINDOW    = 3     # number of consecutive agreeing predictions needed
                             # before the label is shown — prevents flicker

# ─── Load labels ──────────────────────────────────────────────────────────────
if not os.path.exists(CLASSES_PATH):
    raise FileNotFoundError(f"Could not find: {CLASSES_PATH}")
CLASSES = np.load(CLASSES_PATH, allow_pickle=True)
print(f"Loaded {len(CLASSES)} classes.")

# ─── Load Models ──────────────────────────────────────────────────────────────
print("Initializing Models (this may take a moment)...")
feature_extractor = tf.keras.applications.EfficientNetB0(
    weights='imagenet', include_top=False, pooling='avg'
)
classifier = tf.keras.models.load_model(MODEL_PATH)
print("Models loaded successfully.")

# ─── Camera helpers ───────────────────────────────────────────────────────────
def open_camera(index=0, warmup_frames=10):
    print(f"Opening camera index {index} …")
    cap = cv2.VideoCapture(index)
    if not cap.isOpened():
        print(f"  ✗  cv2.VideoCapture({index}) failed to open.")
        return None
    time.sleep(0.5)
    for _ in range(warmup_frames):
        cap.read()
    ret, frame = cap.read()
    if not ret or frame is None or frame.size == 0:
        print(f"  ✗  Camera {index} opened but cannot read frames.")
        cap.release()
        return None
    h, w = frame.shape[:2]
    print(f"  ✓  Camera {index} ready  ({w}×{h})")
    return cap

def find_camera(max_index=4):
    for idx in range(max_index + 1):
        cap = open_camera(idx)
        if cap is not None:
            return cap, idx
    return None, -1

# ─── Prediction quality helpers ───────────────────────────────────────────────
def entropy(probs):
    """Shannon entropy of a probability vector. Higher = more uncertain."""
    probs = np.clip(probs, 1e-9, 1.0)
    return float(-np.sum(probs * np.log(probs)))

# ─── Open webcam ──────────────────────────────────────────────────────────────
cap, cam_idx = find_camera()
if cap is None:
    print("\n[ERROR] No working camera found.")
    print("  Close any app using the webcam (Teams, browser, OBS…) and retry.")
    raise SystemExit(1)

# ─── Runtime state ────────────────────────────────────────────────────────────
feature_buffer     = deque(maxlen=SEQUENCE_LENGTH)
prediction_history = deque(maxlen=STABILITY_WINDOW)  # for stability voting

current_prediction = "No sign detected"
confidence         = 0.0
current_entropy    = 0.0
consecutive_fails  = 0
MAX_FAILS          = 10

print(f"\nWebcam {cam_idx} started!  Press 'q' to quit.\n")
print(f"Thresholds → confidence ≥ {CONF_THRESHOLD*100:.0f}%  |  "
      f"entropy ≤ {ENTROPY_THRESHOLD:.1f}  |  "
      f"stability window = {STABILITY_WINDOW} frames\n")

# ─── Main loop ────────────────────────────────────────────────────────────────
while True:
    ret, frame = cap.read()

    if not ret or frame is None or frame.size == 0:
        consecutive_fails += 1
        time.sleep(0.05)
        if consecutive_fails >= MAX_FAILS:
            print("[ERROR] Too many frame failures. Exiting.")
            break
        continue
    consecutive_fails = 0

    # ── Pre-process ─────────────────────────────────────────────────────────
    display_frame    = cv2.flip(frame, 1)
    img_rgb          = cv2.cvtColor(display_frame, cv2.COLOR_BGR2RGB)
    img_resized      = cv2.resize(img_rgb, IMAGE_SIZE)

    # ── EfficientNet feature extraction ─────────────────────────────────────
    img_batch        = np.expand_dims(img_resized, axis=0).astype(np.float32)
    img_preprocessed = preprocess_input(img_batch)
    features         = feature_extractor.predict(img_preprocessed, verbose=0)
    feature_buffer.append(features[0])

    # ── BiLSTM classification ────────────────────────────────────────────────
    if len(feature_buffer) == SEQUENCE_LENGTH:
        input_seq = np.expand_dims(np.array(feature_buffer), axis=0)
        probs     = classifier.predict(input_seq, verbose=0)[0]  # shape (50,)

        max_idx  = int(np.argmax(probs))
        max_conf = float(probs[max_idx])
        ent      = entropy(probs)
        current_entropy = ent

        # Gate 1 – confidence threshold
        # Gate 2 – entropy threshold (low entropy = sharp/confident distribution)
        if max_conf >= CONF_THRESHOLD and ent <= ENTROPY_THRESHOLD:
            prediction_history.append(max_idx)
        else:
            prediction_history.append(-1)   # -1 = "no valid prediction"

        # Gate 3 – stability: only update if all recent frames agree
        if (len(prediction_history) == STABILITY_WINDOW
                and len(set(prediction_history)) == 1
                and prediction_history[0] != -1):
            current_prediction = str(CLASSES[prediction_history[0]])
            confidence         = max_conf
        elif all(p == -1 for p in prediction_history):
            current_prediction = "No sign detected"
            confidence         = 0.0

    # ── UI overlay ──────────────────────────────────────────────────────────
    is_idle = current_prediction == "No sign detected"

    overlay = display_frame.copy()
    cv2.rectangle(overlay, (0, 0), (500, 110), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.55, display_frame, 0.45, 0, display_frame)

    label_color = (160, 160, 160) if is_idle else (0, 255, 80)
    cv2.putText(display_frame,
                f"SIGN: {current_prediction}",
                (10, 45), cv2.FONT_HERSHEY_SIMPLEX, 1.0, label_color, 2)

    status_str = (f"CONF: {confidence*100:.1f}%  |  "
                  f"H: {current_entropy:.2f}/{ENTROPY_THRESHOLD:.1f}  |  "
                  f"buf: {len(feature_buffer)}/{SEQUENCE_LENGTH}")
    cv2.putText(display_frame, status_str,
                (10, 82), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 200, 200), 1)

    cv2.imshow("ISL Recognition  [q = quit]", display_frame)
    if cv2.waitKey(10) & 0xFF == ord("q"):
        print("Quit requested.")
        break

# ─── Cleanup ──────────────────────────────────────────────────────────────────
cap.release()
cv2.destroyAllWindows()
print("Done.")
