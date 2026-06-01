import os
import cv2
import time
import numpy as np
import tensorflow as tf
from collections import deque
from tensorflow.keras.applications.efficientnet import preprocess_input

# ─── Configuration ────────────────────────────────────────────────────────────
MODEL_PATH    = r"D:\Projects\Github\New folder\model_outputs\best_effnet_bilstm.h5"
CLASSES_PATH  = r"D:\Projects\Github\New folder\model_outputs\classes.npy"
SEQUENCE_LENGTH = 30
IMAGE_SIZE      = (224, 224)
CONF_THRESHOLD  = 0.5
CAMERA_INDEX    = 0   # ← try 1 or 2 if 0 still fails

# ─── Load labels ─────────────────────────────────────────────────────────────
if not os.path.exists(CLASSES_PATH):
    raise FileNotFoundError(f"Could not find: {CLASSES_PATH}")
CLASSES = np.load(CLASSES_PATH, allow_pickle=True)
print(f"Loaded {len(CLASSES)} classes.")

# ─── Load Models ─────────────────────────────────────────────────────────────
print("Initializing Models (this may take a moment)...")
feature_extractor = tf.keras.applications.EfficientNetB0(
    weights='imagenet', include_top=False, pooling='avg'
)
classifier = tf.keras.models.load_model(MODEL_PATH)
print("Models loaded successfully.")

# ─── Camera helper ───────────────────────────────────────────────────────────
def open_camera(index=0, warmup_frames=10):
    """
    Try to open the camera at `index` using DirectShow (Windows).
    Reads and discards `warmup_frames` to let the sensor stabilise.
    Returns the VideoCapture object, or None on failure.
    """
    print(f"Opening camera index {index} …")
    cap = cv2.VideoCapture(index)

    if not cap.isOpened():
        print(f"  ✗  cv2.VideoCapture({index}) failed to open.")
        return None

    # Give the driver a moment to initialise
    time.sleep(0.5)

    # Flush initial frames – first few are often blank/corrupt
    for _ in range(warmup_frames):
        cap.read()

    # Final check
    ret, frame = cap.read()
    if not ret or frame is None or frame.size == 0:
        print(f"  ✗  Camera {index} opened but cannot read frames.")
        cap.release()
        return None

    h, w = frame.shape[:2]
    print(f"  ✓  Camera {index} ready  ({w}×{h})")
    return cap


def find_camera(max_index=4):
    """Scan indices 0‥max_index until one works."""
    for idx in range(max_index + 1):
        cap = open_camera(idx)
        if cap is not None:
            return cap, idx
    return None, -1


# ─── Open webcam ─────────────────────────────────────────────────────────────
cap, cam_idx = find_camera()

if cap is None:
    print("\n[ERROR] No working camera found. Things to check:")
    print("  1. Close any app that might be using the webcam (Teams, OBS, browser, etc.)")
    print("  2. Try unplugging & re-plugging the camera.")
    print("  3. Verify the camera works in Windows Camera app.")
    raise SystemExit(1)

# ─── Runtime state ────────────────────────────────────────────────────────────
feature_buffer     = deque(maxlen=SEQUENCE_LENGTH)
current_prediction = "Waiting…"
confidence         = 0.0
consecutive_fails  = 0
MAX_FAILS          = 10          # exit if this many frames fail in a row

print(f"\nWebcam {cam_idx} started!  Press 'q' to exit.\n")

# ─── Main loop ────────────────────────────────────────────────────────────────
while True:
    ret, frame = cap.read()

    # ── Robust frame-read failure handling ──────────────────────────────────
    if not ret or frame is None or frame.size == 0:
        consecutive_fails += 1
        print(f"  ⚠  Frame grab failed ({consecutive_fails}/{MAX_FAILS}) – retrying…")
        time.sleep(0.05)
        if consecutive_fails >= MAX_FAILS:
            print("[ERROR] Too many consecutive frame failures. Exiting.")
            break
        continue
    consecutive_fails = 0          # reset on success

    # ── Pre-process for display & model ─────────────────────────────────────
    display_frame = cv2.flip(frame, 1)                          # mirror
    img_rgb       = cv2.cvtColor(display_frame, cv2.COLOR_BGR2RGB)
    img_resized   = cv2.resize(img_rgb, IMAGE_SIZE)

    # ── Feature extraction (EfficientNet) ───────────────────────────────────
    img_batch       = np.expand_dims(img_resized, axis=0).astype(np.float32)
    img_preprocessed = preprocess_input(img_batch)
    features        = feature_extractor.predict(img_preprocessed, verbose=0)
    feature_buffer.append(features[0])

    # ── Classification (BiLSTM) — only when buffer is full ──────────────────
    if len(feature_buffer) == SEQUENCE_LENGTH:
        input_seq     = np.expand_dims(np.array(feature_buffer), axis=0)
        probs         = classifier.predict(input_seq, verbose=0)
        max_idx       = np.argmax(probs)
        max_conf      = probs[0][max_idx]

        if max_conf >= CONF_THRESHOLD:
            current_prediction = str(CLASSES[max_idx])
            confidence         = float(max_conf)

    # ── Overlay UI ──────────────────────────────────────────────────────────
    # Semi-transparent dark banner at the top
    overlay = display_frame.copy()
    cv2.rectangle(overlay, (0, 0), (420, 95), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.55, display_frame, 0.45, 0, display_frame)

    cv2.putText(display_frame,
                f"SIGN: {current_prediction}",
                (10, 42), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 80), 2)
    cv2.putText(display_frame,
                f"CONF: {confidence * 100:.1f}%  |  buf: {len(feature_buffer)}/{SEQUENCE_LENGTH}",
                (10, 78), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (220, 220, 220), 1)

    cv2.imshow("ISL Recognition  [q = quit]", display_frame)

    if cv2.waitKey(10) & 0xFF == ord("q"):
        print("Quit requested.")
        break

# ─── Cleanup ─────────────────────────────────────────────────────────────────
cap.release()
cv2.destroyAllWindows()
print("Done.")
