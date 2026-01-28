import os
import cv2
import numpy as np
from skimage.feature import hog
from tqdm import tqdm

import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

import joblib
import time

DATA_DIR = "Data"
IMG_SIZE = 48

EMOTIONS = ["Angry", "Fear", "Happy", "Sad", "Surprise", "neutral"]
LABEL_MAP = {emo: i for i, emo in enumerate(EMOTIONS)}

# LOAD DATA
print("\n[INFO] Loading dataset...")
X, y = [], []

for emo in EMOTIONS:
    folder = os.path.join(DATA_DIR, emo)
    images = os.listdir(folder)
    print(f"[INFO] Loading {emo} ({len(images)} images)")

    for img_name in tqdm(images, desc=f"{emo}", leave=False):
        path = os.path.join(folder, img_name)
        img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
        if img is None:
            continue

        img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))

        feat = hog(
            img,
            orientations=9,
            pixels_per_cell=(8, 8),
            cells_per_block=(2, 2),
            block_norm="L2-Hys",
            transform_sqrt=True
        )

        X.append(feat)
        y.append(LABEL_MAP[emo])

X = np.array(X)
y = np.array(y)

print("[INFO] Dataset loaded successfully")
print("[INFO] Total samples:", X.shape[0])

for i, emo in enumerate(EMOTIONS):
    print(f"  {emo:9s}: {(y == i).sum()}")

# TRAIN / TEST SPLIT
print("\n[INFO] Splitting data (80% train / 20% test)...")

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    stratify=y,
    random_state=42
)

print("[INFO] Train samples:", X_train.shape[0])
print("[INFO] Test samples :", X_test.shape[0])

# SCALING + PCA
print("\n[INFO] Applying StandardScaler...")
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test  = scaler.transform(X_test)

print("[INFO] Applying PCA (300 components)...")
pca = PCA(n_components=300, random_state=42)
X_train = pca.fit_transform(X_train)
X_test  = pca.transform(X_test)

print("[INFO] PCA completed")
print("[INFO] Reduced feature size:", X_train.shape[1])

# TRAIN SVM
print("\n[INFO] Training RBF SVM ")
start_time = time.time()

svm = SVC(
    kernel="rbf",
    C=10,
    gamma=0.003,
    class_weight="balanced",
    probability=True
)

svm.fit(X_train, y_train)

end_time = time.time()
print(f"[INFO] Training finished in {(end_time - start_time)/60:.2f} minutes")

print("\n[INFO] Evaluating model...")
y_pred = svm.predict(X_test)

acc = accuracy_score(y_test, y_pred)
print(f"\n[RESULT] Test Accuracy: {acc:.4f}\n")

print("[RESULT] Classification Report:")
print(classification_report(y_test, y_pred, target_names=EMOTIONS))


cm = confusion_matrix(y_test, y_pred)

plt.figure(figsize=(7, 5))
sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=EMOTIONS,
    yticklabels=EMOTIONS
)
plt.title("Confusion Matrix – HOG + PCA + RBF SVM")
plt.xlabel("Predicted Label")
plt.ylabel("True Label")
plt.tight_layout()
plt.show()

# SAVE MODEL
joblib.dump((svm, scaler, pca), "emotion_hog_svm.pkl")
print("\n[INFO] Model saved as emotion_hog_svm.pkl")
