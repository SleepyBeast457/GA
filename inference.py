import os
import cv2
import numpy as np
import tensorflow as tf
from tensorflow.keras.applications.efficientnet import preprocess_input

# 1. Configuration (Matching your training setup)
MODEL_PATH = "model_outputs/best_effnet_bilstm.h5"
SEQUENCE_LENGTH = 30
IMAGE_SIZE = (224, 224)

# 2. Reconstruct/Load Label Names
# Since we used LabelEncoder, we need the original class list.
# If you don't have the classes saved, you can manually list them here 
# in the EXACT alphabetical order they appeared in your dataset.
# Load classes dynamically from the saved file
CLASSES_PATH = "model_outputs/classes.npy"

if os.path.exists(CLASSES_PATH):
    CLASSES = np.load(CLASSES_PATH, allow_pickle=True)
    print(f"Loaded {len(CLASSES)} classes.")
else:
    print("Warning: classes.npy not found. Using numeric IDs only.")
    CLASSES = None

def sample_frames(video_path, seq_len=SEQUENCE_LENGTH):
    """Uniformly samples frames from a video, matching training preprocessing."""
    cap = cv2.VideoCapture(video_path)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    frames = []
    
    if total_frames == 0:
        return None

    indices = np.linspace(0, total_frames - 1, seq_len, dtype=int)
    for idx in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ret, frame = cap.read()
        if ret:
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frame = cv2.resize(frame, IMAGE_SIZE)
            frames.append(frame)
    cap.release()
    
    while len(frames) < seq_len and len(frames) > 0:
        frames.append(frames[-1])
        
    return np.array(frames) if len(frames) == seq_len else None

def run_inference(video_path):
    # 1. Load Models
    print("Loading EfficientNet feature extractor...")
    base_model = tf.keras.applications.EfficientNetB0(weights='imagenet', include_top=False, pooling='avg')
    
    print(f"Loading trained BiLSTM model from {MODEL_PATH}...")
    model = tf.keras.models.load_model(MODEL_PATH)

    # 2. Preprocess Video
    print(f"Processing video: {video_path}")
    raw_frames = sample_frames(video_path)
    if raw_frames is None:
        print("Error: Could not read frames from video.")
        return

    # Preprocess for EfficientNet
    processed_seq = preprocess_input(raw_frames.astype(np.float32))
    
    # 3. Extract Features
    print("Extracting features...")
    features = base_model.predict(processed_seq, verbose=0) # Result: (30, 1280)
    features = np.expand_dims(features, axis=0)           # Result: (1, 30, 1280)

    # 4. Predict
    print("Predicting sign...")
    prediction_probs = model.predict(features, verbose=0)
    predicted_idx = np.argmax(prediction_probs)
    confidence = prediction_probs[0][predicted_idx]

    # 5. Output Result
    if CLASSES:
        predicted_label = CLASSES[predicted_idx]
    else:
        predicted_label = f"Class ID {predicted_idx}"

    print("-" * 30)
    print(f"PREDICTION: {predicted_label}")
    print(f"CONFIDENCE: {confidence*100:.2f}%")
    print("-" * 30)

if __name__ == "__main__":
    # Change this to the path of a video you want to test
    test_video = "path/to/your/test_video.mp4" 
    
    if os.path.exists(test_video):
        run_inference(test_video)
    else:
        print(f"File not found: {test_video}")