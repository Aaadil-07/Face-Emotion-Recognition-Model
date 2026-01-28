import cv2
import numpy as np
from skimage.feature import hog
import joblib
import os


IMG_SIZE = 48
EMOTIONS = ["Angry", "Fear", "Happy", "Sad", "Surprise", "neutral"]

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "emotion_hog_svm.pkl")
CASCADE_PATH = os.path.join(BASE_DIR, "haarcascade_frontalface_default.xml")


svm, scaler, pca = joblib.load(MODEL_PATH)
print("[INFO] Model loaded successfully")


face_cascade = cv2.CascadeClassifier(CASCADE_PATH)

cap = cv2.VideoCapture(0)

print("[INFO] Press 'q' to quit")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    faces = face_cascade.detectMultiScale(
        gray,
        scaleFactor=1.3,
        minNeighbors=5,
        minSize=(60, 60)
    )

    for (x, y, w, h) in faces:
        face = gray[y:y+h, x:x+w]
        face = cv2.resize(face, (IMG_SIZE, IMG_SIZE))

        # ---------- HOG ----------
        feat = hog(
            face,
            orientations=9,
            pixels_per_cell=(8, 8),
            cells_per_block=(2, 2),
            block_norm="L2-Hys",
            transform_sqrt=True
        )

        feat = feat.reshape(1, -1)

        # ---------- SCALE + PCA ----------
        feat = scaler.transform(feat)
        feat = pca.transform(feat)

        # ---------- PREDICT ----------
        pred = svm.predict(feat)[0]
        label = EMOTIONS[pred]

        # ---------- DRAW ----------
        cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
        cv2.putText(
            frame,
            label,
            (x, y - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            (0, 255, 0),
            2
        )

    cv2.imshow("Real-Time Emotion Detection", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
