# Face Mask Detection System

A Computer Vision mini-project that detects faces and classifies
whether each person is wearing a face mask — with real-time webcam
support and static image upload mode.

---

## Quick Setup

### 1. Install dependencies

```bash
pip install opencv-python numpy tensorflow
```

### 2. Place the model file

Put your pre-trained `mask_detector.model` file in this folder.
Without it, the system runs in **face-detection-only mode** (orange boxes).

### 3. Run

```bash
python mask_detection.py
```

---

## File Structure

```
cvproject2/
├── mask_detection.py       <- main program
├── mask_detector.model     <- CNN model (you supply this)
├── REPORT.md               <- full project report + viva Q&A
└── README.md               <- this file
```

---

## Menu Options

```
==================================================
   FACE MASK DETECTION SYSTEM
==================================================
  1. Real-time Webcam Detection
  2. Image Upload Detection
  3. Exit Program
==================================================
```

| Option | Description |
|---|---|
| **1** | Opens your webcam. Press **ESC** to exit, **S** to save a frame. |
| **2** | Asks for an image path, processes it, and saves `detection_result.jpg`. |
| **3** | Exits the program cleanly. |

---

## Output Colours

| Colour | Meaning |
|---|---|
| 🟩 Green box | Mask detected |
| 🟥 Red box | No Mask detected |
| 🟧 Orange box | Face detected (no model loaded) |

---

## Key Functions

| Function | Purpose |
|---|---|
| `load_face_detector()` | Loads Haar Cascade XML |
| `load_mask_model()` | Loads CNN model from disk |
| `detect_faces()` | Finds all faces in a grayscale image |
| `preprocess_face()` | Resize + normalise + add batch dim |
| `classify_face()` | Runs model inference, returns label + confidence |
| `draw_annotation()` | Draws bounding box and text on frame |
| `detect_mask()` | Full pipeline for one frame/image |
| `webcam_mode()` | Real-time webcam loop |
| `image_mode()` | Static image processing |
| `main()` | Entry point + menu loop |

---

## Requirements

- Python 3.8+
- OpenCV 4.x (`opencv-python`)
- NumPy 1.x
- TensorFlow 2.x
