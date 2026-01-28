# realtime_kaggle6_rbf.py
# Real-time emotion detection for 6-class model:
# Angry, Fear, Happy, Sad, Surprise, Neutral

import os
import cv2
import numpy as np
from collections import deque
from time import time
from skimage.feature import hog
import joblib

IMG_SIZE = 48

# 0: Angry, 1: Fear, 2: Happy, 3: Sad, 4: Surprise, 5: Neutral
EMOTION_NAMES = ["Angry", "Fear", "Happy", "Sad", "Surprise", "Neutral"]

PREDICT_EVERY_N_FRAMES = 3   # run SVM every N frames
SMOOTH_WINDOW = 5            # history length for majority vote


def load_model():
    try:
        base_dir = os.path.dirname(os.path.abspath(__file__))
    except NameError:
        base_dir = os.getcwd()

    model_path = os.path.join(base_dir, "kaggle6_hog_rbf_svm.pkl")
    if not os.path.isfile(model_path):
        raise FileNotFoundError(f"Model file not found: {model_path}")

    print(f"[INFO] Loading model from: {model_path}")
    clf = joblib.load(model_path)
    print("[INFO] Model loaded.")
    return clf


def preprocess_face(face_gray: np.ndarray) -> np.ndarray:
    face_resized = cv2.resize(face_gray, (IMG_SIZE, IMG_SIZE))
    face_resized = face_resized.astype("float32") / 255.0
    return face_resized


def extract_hog_single(img_48: np.ndarray) -> np.ndarray:
    features = hog(
        img_48,
        orientations=9,
        pixels_per_cell=(8, 8),
        cells_per_block=(2, 2),
        block_norm="L2-Hys"
    )
    return features.reshape(1, -1)


def majority_vote(history: deque):
    if not history:
        return None
    counts = {}
    for x in history:
        counts[x] = counts.get(x, 0) + 1
    return max(counts, key=counts.get)


def main():
    clf = load_model()

    cascade_path = os.path.join(
        cv2.data.haarcascades, "haarcascade_frontalface_default.xml"
    )
    face_cascade = cv2.CascadeClassifier(cascade_path)
    if face_cascade.empty():
        raise RuntimeError("Failed to load Haar cascade.")

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("[ERROR] Cannot open camera.")
        return

    print("[INFO] Press 'q' to quit.")

    frame_count = 0
    pred_history = deque(maxlen=SMOOTH_WINDOW)
    last_smooth_pred = None

    prev_time = time()
    fps = 0.0

    while True:
        ret, frame = cap.read()
        if not ret:
            print("[WARN] Failed to grab frame.")
            break

        frame_count += 1

        # Smaller frame for faster detection
        small_frame = cv2.resize(frame, None, fx=0.75, fy=0.75)
        gray_small = cv2.cvtColor(small_frame, cv2.COLOR_BGR2GRAY)

        faces_small = face_cascade.detectMultiScale(
            gray_small,
            scaleFactor=1.3,
            minNeighbors=5,
            minSize=(50, 50)
        )

        scale_x = frame.shape[1] / small_frame.shape[1]
        scale_y = frame.shape[0] / small_frame.shape[0]

        biggest_face = None
        biggest_area = 0
        for (x_s, y_s, w_s, h_s) in faces_small:
            area = w_s * h_s
            if area > biggest_area:
                biggest_area = area
                biggest_face = (x_s, y_s, w_s, h_s)

        if biggest_face is not None:
            x_s, y_s, w_s, h_s = biggest_face
            x = int(x_s * scale_x)
            y = int(y_s * scale_y)
            w = int(w_s * scale_x)
            h = int(h_s * scale_y)

            gray_full = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            face_gray = gray_full[y:y + h, x:x + w]

            # Predict every N frames
            if frame_count % PREDICT_EVERY_N_FRAMES == 0:
                face_img_48 = preprocess_face(face_gray)
                hog_feat = extract_hog_single(face_img_48)
                pred_label = int(clf.predict(hog_feat)[0])
                pred_history.append(pred_label)

            smooth_pred = majority_vote(pred_history)
            if smooth_pred is not None:
                last_smooth_pred = smooth_pred

            if last_smooth_pred is not None:
                emotion = EMOTION_NAMES[last_smooth_pred]
            else:
                emotion = "..."

            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
            cv2.putText(
                frame,
                emotion,
                (x, y - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 0),
                2,
                cv2.LINE_AA
            )

        # FPS calc
        curr_time = time()
        dt = curr_time - prev_time
        if dt > 0:
            fps = 0.9 * fps + 0.1 * (1.0 / dt)
        prev_time = curr_time

        cv2.putText(
            frame,
            f"FPS: {fps:.1f}",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 255),
            2,
            cv2.LINE_AA
        )

        cv2.imshow("Emotion Detection (6-class HOG + RBF SVM)", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
