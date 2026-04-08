import os
import sys
import zipfile
import shutil
import urllib.request

import numpy as np

# ── Keras / TensorFlow ───────────────────────────────────────────────────────
try:
    from tensorflow.keras.preprocessing.image import ImageDataGenerator
    from tensorflow.keras.applications import MobileNetV2
    from tensorflow.keras.layers import (AveragePooling2D, Dropout,
                                         Flatten, Dense, Input)
    from tensorflow.keras.models import Model
    from tensorflow.keras.optimizers import Adam
    from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
    from tensorflow.keras.utils import to_categorical
    from tensorflow.keras.models import load_model
    import tensorflow as tf
except ImportError:
    print("[ERROR] TensorFlow is not installed.  Run: pip install tensorflow")
    sys.exit(1)

from sklearn.preprocessing import LabelBinarizer
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
import cv2

# ── sklearn check ────────────────────────────────────────────────────────────
try:
    from sklearn.preprocessing import LabelBinarizer
    from sklearn.model_selection import train_test_split
    from sklearn.metrics import classification_report
except ImportError:
    print("[ERROR] scikit-learn is not installed.  Run: pip install scikit-learn")
    sys.exit(1)


# =============================================================================
# CONFIGURATION
# =============================================================================

# Public dataset — MIT licenced, no login required
DATASET_URL  = ("https://github.com/chandrikadeb7/Face-Mask-Detection/"
                "archive/refs/heads/master.zip")
DATASET_ZIP  = "face_mask_dataset.zip"
DATASET_DIR  = "face_mask_dataset"          # extraction target
# After extraction the images live in:
MASK_DIR     = os.path.join(DATASET_DIR,
               "Face-Mask-Detection-master", "dataset", "with_mask")
NO_MASK_DIR  = os.path.join(DATASET_DIR,
               "Face-Mask-Detection-master", "dataset", "without_mask")

MODEL_OUTPUT = "mask_detector.h5"       # final saved model path

# Training hyper-parameters
IMG_SIZE    = 224    # MobileNetV2 default input
BATCH_SIZE  = 32
INIT_LR     = 1e-4
NUM_EPOCHS  = 5      # 5 epochs is enough for fine-tuning
TEST_SPLIT  = 0.20   # 80 % train / 20 % test


# =============================================================================
# STEP 1 — DOWNLOAD DATASET
# =============================================================================

def download_dataset():
    """
    Download the public Face Mask Detection dataset zip from GitHub.
    Skips download if the zip already exists locally.
    """
    if os.path.exists(MASK_DIR) and os.path.exists(NO_MASK_DIR):
        print("[INFO] Dataset folder already present — skipping download.\n")
        return

    if not os.path.exists(DATASET_ZIP):
        print(f"[INFO] Downloading dataset from GitHub ...")
        print(f"       URL : {DATASET_URL}")
        print("       This may take a minute (~50 MB) ...\n")

        def _show_progress(block_num, block_size, total_size):
            downloaded = block_num * block_size
            if total_size > 0:
                pct = min(downloaded / total_size * 100, 100)
                bar = int(pct / 2)
                print(f"\r  [{('#' * bar):<50}] {pct:.1f}%", end="", flush=True)

        urllib.request.urlretrieve(DATASET_URL, DATASET_ZIP, _show_progress)
        print("\n[INFO] Download complete.")
    else:
        print("[INFO] Zip file already downloaded — skipping.\n")

    print("[INFO] Extracting dataset ...")
    os.makedirs(DATASET_DIR, exist_ok=True)
    with zipfile.ZipFile(DATASET_ZIP, "r") as zf:
        zf.extractall(DATASET_DIR)
    print("[INFO] Extraction complete.\n")


# =============================================================================
# STEP 2 — LOAD AND PREPROCESS IMAGES
# =============================================================================

def load_images():
    """
    Read all images from the with_mask and without_mask directories.
    Resize each to IMG_SIZE x IMG_SIZE and apply MobileNetV2 preprocessing.

    Returns
    -------
    data   : np.ndarray  shape (N, IMG_SIZE, IMG_SIZE, 3)
    labels : list of str  "with_mask" or "without_mask"
    """
    data   = []
    labels = []

    categories = {
        "with_mask":    MASK_DIR,
        "without_mask": NO_MASK_DIR,
    }

    for label, folder in categories.items():
        files = [f for f in os.listdir(folder)
                 if f.lower().endswith((".jpg", ".jpeg", ".png"))]
        print(f"[INFO] Loading {len(files):>4} images from '{label}' ...")

        for fname in files:
            img_path = os.path.join(folder, fname)
            img      = cv2.imread(img_path)

            if img is None:
                continue   # skip unreadable files

            # Resize → RGB → MobileNetV2 preprocessing (scales to [-1, 1])
            img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            img = preprocess_input(img)    # MobileNetV2 expects this

            data.append(img)
            labels.append(label)

    data = np.array(data, dtype="float32")
    print(f"\n[INFO] Total images loaded: {len(data)}\n")
    return data, labels


# =============================================================================
# STEP 3 — BUILD MODEL  (MobileNetV2 + custom head)
# =============================================================================

def build_model(num_classes=2):
    """
    Build a transfer-learning model:
      - Base  : MobileNetV2 (ImageNet weights, top removed, frozen)
      - Head  : AveragePooling → Flatten → Dense(128, ReLU) → Dropout → Dense(2, Softmax)

    Returns
    -------
    keras.Model — compiled and ready for training
    """
    print("[INFO] Building MobileNetV2-based model ...")

    # Load MobileNetV2 without the classification top
    base_model = MobileNetV2(
        weights="imagenet",
        include_top=False,
        input_tensor=Input(shape=(IMG_SIZE, IMG_SIZE, 3))
    )

    # Freeze the base — we only train the custom head
    base_model.trainable = False

    # Custom classification head
    head = base_model.output
    head = AveragePooling2D(pool_size=(7, 7))(head)
    head = Flatten()(head)
    head = Dense(128, activation="relu")(head)
    head = Dropout(0.5)(head)
    head = Dense(num_classes, activation="softmax")(head)

    model = Model(inputs=base_model.input, outputs=head)

    # Compile
    optimizer = Adam(learning_rate=INIT_LR)
    model.compile(
        loss="binary_crossentropy",
        optimizer=optimizer,
        metrics=["accuracy"]
    )

    print(f"  Base layers : {len(base_model.layers)}  (frozen)")
    print(f"  Head layers : 5  (trainable)")
    print(f"  Input shape : ({IMG_SIZE}, {IMG_SIZE}, 3)")
    print(f"  Output      : {num_classes} classes  (softmax)\n")

    return model


# =============================================================================
# STEP 4 — TRAIN
# =============================================================================

def train(model, X_train, X_test, y_train, y_test):
    """
    Train with data augmentation on training split.
    Returns the training history.
    """
    # Data augmentation to improve generalisation
    aug = ImageDataGenerator(
        rotation_range=20,
        zoom_range=0.15,
        width_shift_range=0.2,
        height_shift_range=0.2,
        shear_range=0.15,
        horizontal_flip=True,
        fill_mode="nearest"
    )

    print(f"[INFO] Training for {NUM_EPOCHS} epochs  "
          f"(batch size = {BATCH_SIZE}) ...\n")

    H = model.fit(
        aug.flow(X_train, y_train, batch_size=BATCH_SIZE),
        steps_per_epoch=max(1, len(X_train) // BATCH_SIZE),
        validation_data=(X_test, y_test),
        epochs=NUM_EPOCHS,
        verbose=1
    )

    return H


# =============================================================================
# STEP 5 — EVALUATE AND SAVE
# =============================================================================

def evaluate_and_save(model, X_test, y_test, label_names):
    """
    Print classification report and save the trained model.
    """
    print("\n[INFO] Evaluating model on test set ...")
    y_pred = model.predict(X_test, verbose=0)
    y_pred = np.argmax(y_pred, axis=1)
    y_true = np.argmax(y_test, axis=1)

    print("\n" + classification_report(y_true, y_pred, target_names=label_names))

    print(f"[INFO] Saving model to '{MODEL_OUTPUT}' ...")
    model.save(MODEL_OUTPUT)
    print(f"[INFO] Model saved successfully!\n")
    print("=" * 60)
    print(f"  Done!  Your model is ready.")
    print(f"  File  : {os.path.abspath(MODEL_OUTPUT)}")
    print(f"  Usage : load_model('{MODEL_OUTPUT}')")
    print("=" * 60)


# =============================================================================
# MAIN
# =============================================================================

def main():
    print("\n" + "=" * 60)
    print("  Face Mask Detector — Model Training")
    print("=" * 60 + "\n")

    # ── 1. Download dataset ────────────────────────────────────────────────
    download_dataset()

    # ── 2. Load images ─────────────────────────────────────────────────────
    data, labels = load_images()

    if len(data) == 0:
        print("[ERROR] No images were loaded. "
              "Check that MASK_DIR and NO_MASK_DIR are correct.")
        sys.exit(1)

    # ── 3. Encode labels ───────────────────────────────────────────────────
    lb     = LabelBinarizer()
    labels = lb.fit_transform(labels)      # shape (N, 1)
    labels = to_categorical(labels, num_classes=2)   # shape (N, 2)

    label_names = lb.classes_.tolist()     # e.g. ["with_mask","without_mask"]
    print(f"[INFO] Class labels : {label_names}")
    print(f"[INFO] Label 0 = '{label_names[0]}'  |  "
          f"Label 1 = '{label_names[1]}'\n")

    # ── 4. Train / test split ──────────────────────────────────────────────
    X_train, X_test, y_train, y_test = train_test_split(
        data, labels,
        test_size=TEST_SPLIT,
        stratify=labels,
        random_state=42
    )
    print(f"[INFO] Training samples : {len(X_train)}")
    print(f"[INFO] Test samples     : {len(X_test)}\n")

    # ── 5. Build and train ─────────────────────────────────────────────────
    model = build_model(num_classes=2)
    train(model, X_train, X_test, y_train, y_test)

    # ── 6. Evaluate and save ───────────────────────────────────────────────
    evaluate_and_save(model, X_test, y_test, label_names)

    # ── 7. Quick sanity-check ──────────────────────────────────────────────
    print("\n[INFO] Running quick sanity-check ...")
    loaded = load_model(MODEL_OUTPUT)
    dummy  = np.zeros((1, IMG_SIZE, IMG_SIZE, 3), dtype="float32")
    pred   = loaded.predict(dummy, verbose=0)
    print(f"  Dummy prediction : {pred}")
    print("  Model loads and predicts correctly.\n")

    # ── 8. Print CLASS_LABELS order for mask_detection.py ─────────────────
    print("=" * 60)
    print("  IMPORTANT — Paste this into mask_detection.py:")
    print(f"  CLASS_LABELS = {label_names}")
    print("  (Index 0 = first label, Index 1 = second label)")
    print("=" * 60 + "\n")


if __name__ == "__main__":
    main()
