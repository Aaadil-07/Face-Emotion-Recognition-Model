# train_kaggle6_rbf.py
# HOG + PCA(300) + RBF SVM (balanced) on 6-class dataset:
# Angry, Fear, Happy, Sad, Surprise, Neutral

import os
import numpy as np
import cv2
from skimage.feature import hog
from tqdm import tqdm

import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

import joblib
import datetime

IMG_SIZE = 48

# Folder name (lowercase) -> label id
EMOTION_MAP = {
    "angry": 0,
    "fear": 1,
    "happy": 2,
    "sad": 3,
    "surprise": 4,
    "suprise": 4,   # handle typo folder
    "neutral": 5,
}

EMOTION_NAMES = ["Angry", "Fear", "Happy", "Sad", "Surprise", "Neutral"]


def load_kaggle_dataset(root_dir: str):
    print(f"[INFO] Loading dataset from {root_dir}")

    X = []
    y = []

    if not os.path.isdir(root_dir):
        raise FileNotFoundError(f"Data folder not found: {root_dir}")

    folders = sorted(os.listdir(root_dir))
    print("[INFO] Found folders:", folders)

    for folder in folders:
        folder_path = os.path.join(root_dir, folder)
        if not os.path.isdir(folder_path):
            continue

        key = folder.lower()
        if key not in EMOTION_MAP:
            print(f"[WARN] Skipping unknown folder: {folder}")
            continue

        label = EMOTION_MAP[key]
        files = os.listdir(folder_path)

        print(f"[INFO] Loading {folder} ({len(files)} images)")

        for img_name in tqdm(files, desc=f"{folder}", leave=False):
            img_path = os.path.join(folder_path, img_name)
            img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
            if img is None:
                continue

            img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
            img = img.astype("float32") / 255.0

            X.append(img)
            y.append(label)

    X = np.array(X, dtype="float32")
    y = np.array(y, dtype=int)

    print("[INFO] Loaded:", X.shape, y.shape)
    for i, name in enumerate(EMOTION_NAMES):
        print(f"  {name:9s}: {(y == i).sum()}")

    return X, y


def extract_hog_features(X: np.ndarray) -> np.ndarray:
    hog_list = []
    for img in tqdm(X, desc="Extracting HOG"):
        feat = hog(
            img,
            orientations=9,
            pixels_per_cell=(8, 8),
            cells_per_block=(2, 2),
            block_norm="L2-Hys",
        )
        hog_list.append(feat)
    return np.array(hog_list)


def evaluate(clf, X: np.ndarray, y: np.ndarray, title: str):
    y_pred = clf.predict(X)
    acc = accuracy_score(y, y_pred)

    print(f"\n[{title}] Accuracy: {acc:.4f}")
    print(classification_report(y, y_pred, target_names=EMOTION_NAMES))

    cm = confusion_matrix(y, y_pred)
    plt.figure(figsize=(7, 5))
    sns.heatmap(cm, annot=True, fmt="d",
                xticklabels=EMOTION_NAMES,
                yticklabels=EMOTION_NAMES)
    plt.title(f"Confusion Matrix – {title}")
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.tight_layout()
    plt.show()


def main():
    # Base dir of this script
    try:
        base_dir = os.path.dirname(os.path.abspath(__file__))
    except NameError:
        base_dir = os.getcwd()

    print("[INFO] Base dir:", base_dir)
    data_path = os.path.join(base_dir, "Data")
    print("[INFO] Data path:", data_path)

    # ----- Load images -----
    X, y = load_kaggle_dataset(data_path)

    # ----- Train / Val / Test split -----
    X_train_img, X_temp_img, y_train, y_temp = train_test_split(
        X, y, test_size=0.3, stratify=y, random_state=42
    )

    X_val_img, X_test_img, y_val, y_test = train_test_split(
        X_temp_img, y_temp, test_size=0.5, stratify=y_temp, random_state=42
    )

    print(f"[INFO] Train: {X_train_img.shape}, Val: {X_val_img.shape}, Test: {X_test_img.shape}")

    # ----- HOG features -----
    X_train_hog = extract_hog_features(X_train_img)
    X_val_hog   = extract_hog_features(X_val_img)
    X_test_hog  = extract_hog_features(X_test_img)

    print("[INFO] HOG Train:", X_train_hog.shape)
    print("[INFO] HOG Val  :", X_val_hog.shape)
    print("[INFO] HOG Test :", X_test_hog.shape)

    # ----- PCA + RBF SVM (balanced) -----
    clf = make_pipeline(
        StandardScaler(),
        PCA(n_components=300),
        SVC(
            kernel="rbf",
            C=10.0,
            gamma="scale",
            class_weight="balanced",
            probability=False,
            random_state=42,
        )
    )

    model_path = os.path.join(base_dir, "kaggle6_hog_rbf_svm.pkl")
    backup_path = os.path.join(
        base_dir,
        "kaggle6_hog_rbf_svm_" + datetime.datetime.now().strftime("%Y%m%d_%H%M%S") + ".pkl"
    )

    print("[DEBUG] Main model path:", model_path)
    print("[DEBUG] Backup model path:", backup_path)

    trained_ok = False

    try:
        print("[INFO] Training RBF SVM...")
        clf.fit(X_train_hog, y_train)
        trained_ok = True
        print("[INFO] Training complete.")

        evaluate(clf, X_val_hog,  y_val,  "Validation")
        evaluate(clf, X_test_hog, y_test, "Test")

    except KeyboardInterrupt:
        print("\n[WARN] Training interrupted by user (Ctrl+C). Model may be incomplete.")
    except Exception as e:
        print(f"[ERROR] Exception during training: {e}")
    finally:
        if trained_ok:
            try:
                print("[INFO] Saving trained model (compressed)...")
                joblib.dump(clf, model_path, compress=3)
                print(f"[INFO] Saved model to: {model_path}")

                joblib.dump(clf, backup_path, compress=3)
                print(f"[INFO] Saved backup model to: {backup_path}")
            except Exception as e:
                print(f"[ERROR] Failed to save model: {e}")
        else:
            print("[INFO] Model was not fully trained. Not saving .pkl.")


if __name__ == "__main__":
    main()
