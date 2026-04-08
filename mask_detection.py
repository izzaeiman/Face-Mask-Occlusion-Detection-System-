import cv2
import numpy as np
import os
import time
import threading
try:
    import winsound
except ImportError:
    winsound = None # For non-Windows platforms, fallback smoothly
from datetime import datetime

# ─────────────────────────────────────────────────────────────────────────────
# importing TensorFlow/Keras
# ─────────────────────────────────────────────────────────────────────────────
try:
    from tensorflow.keras.models import load_model
    from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
except ImportError:
    print("[ERROR] TensorFlow is not installed.")
    print("  Run: pip install tensorflow")
    exit(1)


# =============================================================================
# CONFIGURATION CONSTANTS
# =============================================================================

# URL and paths for the advanced OpenCV DNN Face Detector
PROTOTXT_PATH = "deploy.prototxt"
CAFFEMODEL_PATH = "res10_300x300_ssd_iter_140000.caffemodel"

# Path to the pre-trained CNN mask detector model
MODEL_PATH = "mask_detector.h5"

# Model input image dimensions (must match what the model was trained on)
IMG_SIZE = 224

# Class labels — index 0 = Mask, index 1 = No Mask
# (Order depends on how the model was trained; adjust if needed)
CLASS_LABELS = ["with_mask", "without_mask"]

# Bounding-box colours (BGR format used by OpenCV)
COLOR_MASK    = (0, 255, 0)   # Green  → Mask
COLOR_NO_MASK = (0, 0, 255)   # Red    → No Mask

# Detection parameters for DNN
CONFIDENCE_THRESHOLD = 0.5   # Minimum confidence to detect a face

# Output directory — all saved images go here
OUTPUT_DIR = "output"

# Session-level counter: tracks how many images were saved this run
_session_save_count = 0

# Alert configuration
ALERT_THRESHOLD_SECONDS = 2.5
ALERT_COOLDOWN_SECONDS  = 5.0
_session_violations = 0

# =============================================================================
# FACE OCCLUSION DETECTION CONFIGURATION
# =============================================================================

# How far beyond the face box to search for hands (fraction of face size).
PERI_FACE_EXPAND = 0.80   # 80%: gives plenty of room for a hand entering the frame

# YCrCb skin thresholds (inclusive range for typical human skin tones)
# Cr (red-diff) and Cb (blue-diff) are the key channels; Y is luma (ignored via 0-255).
YCRCB_SKIN_LOWER = np.array([0,  128, 70],  dtype=np.uint8)
YCRCB_SKIN_UPPER = np.array([255, 185, 135], dtype=np.uint8)

# Minimum hand contour area as fraction of the face area.
HAND_MIN_FACE_FRACTION = 0.08   # 8 % of face area minimum

# Maximum hand contour area as fraction of the face area.
# Rejects enormous blobs (neck, shoulder, body) that are clearly not a hand.
HAND_MAX_FACE_FRACTION = 1.8    # must be smaller than 1.8x the face area

# Fraction of the hand’s bounding box that must lie OUTSIDE the face box.
HAND_OUTSIDE_FRACTION_MIN = 0.25

# Fraction of the face box area the hand must cover to count as occlusion.
OCCLUSION_FACE_OVERLAP_MIN = 0.05

# The center-Y of a valid hand contour must not be below this fraction
HAND_CENTER_Y_MAX_FRACTION = 1.10

COLOR_OCCLUDE = (0, 165, 255)    # Orange → confirmed occlusion
OCCLUSION_COOLDOWN_SECONDS = 3.0
_session_occlusions = 0


# =============================================================================
# ASYNC AUDIO UTILITIES
# =============================================================================

def play_alert_sound():
    """
    Play a beep sound asynchronously so it doesn't freeze the webcam frame rate.
    """
    if winsound is not None:
        # Beep freq 1000Hz, duration 500ms
        threading.Thread(target=winsound.Beep, args=(1000, 500), daemon=True).start()
    else:
        print("\a") # generic console bell if winsound fails


def play_occlusion_alert():
    """
    Play an occlusion alert sound asynchronously (distinct double, high-pitch beep).
    """
    if winsound is not None:
        def _beep():
            winsound.Beep(1500, 200) # Higher frequency, shorter duration
            time.sleep(0.1)
            winsound.Beep(1500, 200)
        threading.Thread(target=_beep, daemon=True).start()
    else:
        print("\a\a") # generic console bell twice



# =============================================================================
# OUTPUT STORAGE UTILITIES
# =============================================================================

def setup_output_directory():
    """
    Create the output directory if it does not already exist.

    The folder path is defined by the OUTPUT_DIR constant.
    Called once at program start so every subsequent save is guaranteed
    to have a valid destination.

    Returns
    -------
    str — Absolute path to the output directory.
    """
    abs_output = os.path.abspath(OUTPUT_DIR)

    if not os.path.exists(abs_output):
        try:
            os.makedirs(abs_output)
            print(f"[INFO] Output directory created: {abs_output}")
        except OSError as e:
            print(f"[ERROR] Could not create output directory: {e}")
            print("  Saved images will be written to the current working directory instead.")
            return os.getcwd()  # Fallback: save alongside the script
    else:
        print(f"[INFO] Output directory ready: {abs_output}")

    return abs_output


def generate_output_filename(prefix="output"):
    """
    Build a unique, timestamp-based filename for a saved image.

    Format: <prefix>_YYYYMMDD_HHMMSS.jpg
    Example: output_20260405_172345.jpg

    Parameters
    ----------
    prefix : str — Short string prepended to the filename.

    Returns
    -------
    str — The generated filename (basename only, not a full path).
    """
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    return f"{prefix}_{timestamp}.jpg"


def save_output_image(frame, output_dir, prefix="output"):
    """
    Save a processed (annotated) frame to the output directory.

    The image is saved with JPEG quality=95 to retain annotation clarity.
    All errors (permissions, disk full, etc.) are caught and reported
    without crashing the program.

    Parameters
    ----------
    frame      : np.ndarray — The fully annotated BGR image to save.
    output_dir : str        — Destination directory (absolute path).
    prefix     : str        — Filename prefix (default 'output').

    Returns
    -------
    saved_path : str or None — Full path of the saved file, or None on failure.
    """
    global _session_save_count

    filename   = generate_output_filename(prefix)
    saved_path = os.path.join(output_dir, filename)

    try:
        # imwrite params: JPEG quality = 95 (high quality, small file)
        success = cv2.imwrite(saved_path, frame, [cv2.IMWRITE_JPEG_QUALITY, 95])

        if success:
            _session_save_count += 1
            print(f"[SAVED] Image saved successfully.")
            print(f"        Path : {saved_path}")
            print(f"        Total images saved this session: {_session_save_count}")
            return saved_path
        else:
            print(f"[ERROR] cv2.imwrite() failed for path: {saved_path}")
            print("  Check write permissions for the output directory.")
            return None

    except Exception as e:
        print(f"[ERROR] Unexpected error while saving image: {e}")
        return None


# =============================================================================
# STEP 1 — LOAD RESOURCES
# =============================================================================

def load_face_detector():
    """
    Load OpenCV's Deep Neural Network (DNN) face detector.
    This SSD ResNet10 model is significantly better at detecting masked
    faces and multiple people than the older Haar Cascade.

    Returns
    -------
    cv2.dnn_Net
        The loaded face-detector network.
    """
    # Auto-download models if missing
    if not os.path.exists(PROTOTXT_PATH) or not os.path.exists(CAFFEMODEL_PATH):
        import urllib.request
        print("[INFO] Downloading advanced OpenCV DNN Face Detector models...")
        print("       This will only happen once.")
        urllib.request.urlretrieve("https://raw.githubusercontent.com/opencv/opencv/master/samples/dnn/face_detector/deploy.prototxt", PROTOTXT_PATH)
        urllib.request.urlretrieve("https://raw.githubusercontent.com/opencv/opencv_3rdparty/dnn_samples_face_detector_20170830/res10_300x300_ssd_iter_140000.caffemodel", CAFFEMODEL_PATH)

    print("[INFO] Loading advanced DNN face detector...")
    net = cv2.dnn.readNetFromCaffe(PROTOTXT_PATH, CAFFEMODEL_PATH)
    print("[INFO] DNN face detector loaded successfully.")
    return net


def load_mask_model():
    """
    Load the pre-trained CNN mask-detector model from disk.

    Returns
    -------
    keras.Model or None
        The loaded Keras model, or None if the file is missing.
    """
    if not os.path.exists(MODEL_PATH):
        print(f"[WARNING] Model file '{MODEL_PATH}' not found.")
        print("  The system will run in FACE-DETECTION-ONLY mode.")
        print("  To enable classification, place 'mask_detector.h5' in this directory.\n")
        return None

    print(f"[INFO] Loading mask-detector model from '{MODEL_PATH}' ...")
    model = load_model(MODEL_PATH)
    print("[INFO] CNN model loaded successfully.\n")
    return model


# =============================================================================
# STEP 2 — FACE DETECTION
# =============================================================================

def detect_faces(frame, face_net):
    """
    Detect all faces in a colour image using OpenCV's DNN.

    Parameters
    ----------
    frame    : np.ndarray  — Original BGR image/frame.
    face_net : cv2.dnn_Net — The loaded DNN face detector.

    Returns
    -------
    list of (x, y, w, h) tuples — Bounding boxes of detected faces.
    """
    (h, w) = frame.shape[:2]
    
    # Construct a blob from the image
    blob = cv2.dnn.blobFromImage(frame, 1.0, (300, 300), (104.0, 177.0, 123.0))
    face_net.setInput(blob)
    detections = face_net.forward()

    faces = []
    # Loop over the detections
    for i in range(0, detections.shape[2]):
        confidence = detections[0, 0, i, 2]

        # Filter out weak detections
        if confidence > CONFIDENCE_THRESHOLD:
            # Compute the (x, y)-coordinates of the bounding box
            box = detections[0, 0, i, 3:7] * np.array([w, h, w, h])
            (startX, startY, endX, endY) = box.astype("int")

            # Ensure the bounding boxes fall within the dimensions of the frame
            (startX, startY) = (max(0, startX), max(0, startY))
            (endX, endY) = (min(w - 1, endX), min(h - 1, endY))

            # Convert to (x, y, w, h) format
            width = endX - startX
            height = endY - startY

            # Ignore irrationally small bounding boxes
            if width > 20 and height > 20: 
                faces.append((startX, startY, width, height))

    return faces


# =============================================================================
# STEP 3 — PREPROCESSING
# =============================================================================

def preprocess_face(face_roi_bgr):
    """
    Preprocess a face region-of-interest (ROI) for the CNN model:
      1. Resize to IMG_SIZE × IMG_SIZE
      2. Convert BGR to RGB
      3. Apply MobileNetV2 normalisation (scales to [-1, 1])
      4. Expand dimensions to create a batch of 1

    Parameters
    ----------
    face_roi_bgr : np.ndarray — BGR crop of the face region.

    Returns
    -------
    np.ndarray — Shape (1, IMG_SIZE, IMG_SIZE, 3), ready for model.predict()
    """
    # Resize to expected input size
    face_resized = cv2.resize(face_roi_bgr, (IMG_SIZE, IMG_SIZE))

    # Convert BGR to RGB (training was done on RGB images)
    face_rgb = cv2.cvtColor(face_resized, cv2.COLOR_BGR2RGB)

    # Convert to float and apply MobileNetV2 normalisation [-1.0, 1.0]
    # (Matches training pipeline in train_model.py)
    face_preprocessed = preprocess_input(face_rgb.astype("float32"))

    # Add batch dimension: (H, W, 3) → (1, H, W, 3)
    face_input = np.expand_dims(face_preprocessed, axis=0)

    return face_input


# =============================================================================
# STEP 4 — CLASSIFICATION
# =============================================================================

def classify_face(face_input, model):
    """
    Pass a preprocessed face through the CNN model and return the label
    and confidence score.

    Parameters
    ----------
    face_input : np.ndarray — Preprocessed face, shape (1, 224, 224, 3).
    model      : keras.Model

    Returns
    -------
    label      : str   — "Mask" or "No Mask"
    confidence : float — Probability of the predicted class (0.0 – 1.0)
    """
    # Run inference
    predictions = model.predict(face_input, verbose=0)

    # predictions shape: (1, num_classes)
    # Take the class with the highest probability
    class_idx   = np.argmax(predictions[0])
    confidence  = float(predictions[0][class_idx])
    label       = CLASS_LABELS[class_idx]

    return label, confidence


# =============================================================================
# STEP 4.5 — FACE OCCLUSION (HAND) DETECTION  — Proximity-Zone Method
# =============================================================================
# KEY INSIGHT: Instead of scanning the entire frame for skin (which catches walls,
# wooden furniture, etc.), we ONLY look for skin in a "halo" zone immediately
# surrounding each face. A hand covering the face must physically enter this
# zone — distant backgrounds never will. This eliminates false positives.

def _get_periface_zone(face_box, frame_shape):
    """
    Compute an ASYMMETRIC halo search zone around a face.

    We expand MORE to the sides and top (where hands normally approach from)
    and MUCH LESS below the chin (where the neck/chest skin lives and would
    be constant false positives).

    Returns
    -------
    (ox, oy, ow, oh)  — outer search zone clipped to frame.
    """
    fx, fy, fw, fh = face_box
    fH, fW = frame_shape[:2]

    pad_left  = int(fw * 0.80)   # generous: hand comes from left
    pad_right = int(fw * 0.80)   # generous: hand comes from right
    pad_top   = int(fh * 0.50)   # moderate: hand can come from above
    pad_bot   = int(fh * 0.15)   # minimal:  neck is below — don’t reach far

    ox  = max(0,  fx - pad_left)
    oy  = max(0,  fy - pad_top)
    ox2 = min(fW, fx + fw + pad_right)
    oy2 = min(fH, fy + fh + pad_bot)
    return ox, oy, ox2 - ox, oy2 - oy


def _skin_mask_patch(patch_bgr):
    """
    Create a binary skin mask for a small image patch using YCrCb colorspace.
    YCrCb is preferred over HSV for skin detection because it separates luma (Y)
    from chrominance (Cr, Cb), making it robust to changes in brightness/lighting
    that are common with webcams indoors.

    Parameters
    ----------
    patch_bgr : np.ndarray  — BGR crop to analyse.

    Returns
    -------
    np.ndarray uint8  — binary mask (255 = skin, 0 = not skin)
    """
    # Slight blur to reduce pixel-level noise before thresholding
    blurred = cv2.GaussianBlur(patch_bgr, (5, 5), 0)

    # Convert to YCrCb and threshold for skin
    ycrcb  = cv2.cvtColor(blurred, cv2.COLOR_BGR2YCrCb)
    skin   = cv2.inRange(ycrcb, YCRCB_SKIN_LOWER, YCRCB_SKIN_UPPER)

    # Morphological cleanup: open removes tiny noise, close fills gaps in the hand
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    skin   = cv2.morphologyEx(skin, cv2.MORPH_OPEN,  kernel, iterations=1)
    skin   = cv2.morphologyEx(skin, cv2.MORPH_CLOSE, kernel, iterations=2)
    return skin


def detect_hand_occlusion(frame, face_box):
    """
    Determine if a hand is occluding *face_box* by analysing skin pixels ONLY
    within the halo zone surrounding the face.

    Algorithm
    ---------
    1.  Compute the outer halo search zone (expanded face box, clips to frame).
    2.  Extract the patch corresponding to that outer zone.
    3.  Inside the patch, zero-out the face region itself so face skin is ignored.
    4.  Build a dual-colorspace skin mask on the remaining (peri-face) pixels.
    5.  Find contours, filter by area and aspect ratio.
    6.  For each surviving contour, compute its bounding box in frame coords
        and check two guards:
          Guard A: the contour must be mostly OUTSIDE the face box (it’s a hand
                   approaching from outside, not a face remnant).
          Guard B: it must overlap the face box by at least OCCLUSION_FACE_OVERLAP_MIN
                   (it actually touches/covers the face).

    Returns
    -------
    (occluded : bool, hand_boxes : list of (x,y,w,h) in frame coords)
    """
    fH, fW = frame.shape[:2]
    fx, fy, fw, fh = face_box
    face_area     = fw * fh
    min_hand_area = max(400, int(face_area * HAND_MIN_FACE_FRACTION))
    max_hand_area = int(face_area * HAND_MAX_FACE_FRACTION)  # reject body/neck blobs
    face_bottom_y = fy + fh                                   # chin line in frame coords

    # 1. Asymmetric halo search zone (minimal expansion below chin)
    ox, oy, ow, oh = _get_periface_zone(face_box, frame.shape)

    # 2. Crop the halo patch
    patch = frame[oy:oy + oh, ox:ox + ow].copy()

    # 3. Erase the face region inside the patch
    inner_x1 = fx - ox;  inner_y1 = fy - oy
    inner_x2 = inner_x1 + fw; inner_y2 = inner_y1 + fh
    px1 = max(0, inner_x1);  py1 = max(0, inner_y1)
    px2 = min(ow, inner_x2); py2 = min(oh, inner_y2)
    patch[py1:py2, px1:px2] = 0

    # 4. YCrCb skin mask
    skin = _skin_mask_patch(patch)

    # 5. Contour extraction and multi-guard filtering
    contours, _ = cv2.findContours(skin, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    hand_boxes   = []
    occluded     = False

    for cnt in contours:
        area = cv2.contourArea(cnt)

        # Guard 0a — too small: noise
        if area < min_hand_area:
            continue

        # Guard 0b — too large: this is body/neck skin, NOT a hand
        if area > max_hand_area:
            continue

        cx, cy, cw, ch = cv2.boundingRect(cnt)
        frame_cx = cx + ox
        frame_cy = cy + oy
        box_hand = (frame_cx, frame_cy, cw, ch)

        # Guard 1 — centroid must not be far below the chin
        # Compute contour centroid Y in frame coordinates
        M = cv2.moments(cnt)
        if M["m00"] > 0:
            centroid_y_frame = int(M["m01"] / M["m00"]) + oy
        else:
            centroid_y_frame = frame_cy + ch // 2

        # Reject if the contour's center is below face_bottom * threshold
        if centroid_y_frame > face_bottom_y * HAND_CENTER_Y_MAX_FRACTION:
            continue   # this is neck / chest skin — ignore it

        # Guard 2 — aspect ratio: skip extreme slivers
        aspect = cw / max(ch, 1)
        if aspect > 4.0 or aspect < 0.18:
            continue

        # Guard 3 — hand contour must be MOSTLY outside the face box
        inter_x = max(0, min(fx + fw, frame_cx + cw) - max(fx, frame_cx))
        inter_y = max(0, min(fy + fh, frame_cy + ch) - max(fy, frame_cy))
        inter_a = inter_x * inter_y
        hand_a  = cw * ch

        outside_frac = 1.0 - inter_a / max(hand_a, 1)
        if outside_frac < HAND_OUTSIDE_FRACTION_MIN:
            continue   # mostly inside the face — face remnant, not a hand

        # Guard 4 — must actually touch the face (not just lurking in the halo)
        overlap_of_face = inter_a / max(face_area, 1)
        if overlap_of_face < OCCLUSION_FACE_OVERLAP_MIN:
            continue   # skin blob nearby but not touching the face yet

        # All guards passed → genuine hand occlusion
        hand_boxes.append(box_hand)
        occluded = True

    return occluded, hand_boxes


# =============================================================================
# STEP 5 — DRAW ANNOTATIONS
# =============================================================================

def draw_annotation(frame, x, y, w, h, label, confidence, color):
    """
    Draw a bounding box and a label (with confidence) on the frame.

    Parameters
    ----------
    frame      : np.ndarray — The image/frame to annotate (modified in-place).
    x, y, w, h : int        — Bounding box coordinates.
    label      : str        — "Mask" or "No Mask".
    confidence : float      — Prediction confidence (0.0 – 1.0).
    color      : tuple      — BGR colour for the box and text.
    """
    # Draw the bounding rectangle
    cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)

    # Build the display text
    text = f"{label}: {confidence * 100:.1f}%"

    # Calculate text position: above the bounding box
    text_y = y - 10 if y - 10 > 10 else y + 10

    # Draw a filled background rectangle for legibility
    (text_w, text_h), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
    cv2.rectangle(frame, (x, text_y - text_h - 4), (x + text_w, text_y + 2), color, cv2.FILLED)

    # Draw the text in white over the coloured background
    cv2.putText(
        frame, text,
        (x, text_y),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,          # font scale
        (255, 255, 255),  # white text
        2,             # thickness
        cv2.LINE_AA
    )


# =============================================================================
# STEP 6 — CORE PIPELINE (detect + classify + annotate a single frame/image)
# =============================================================================

def detect_mask(frame, face_net, model):
    """
    Full pipeline for a single frame or image:
      1. Detect all faces via DNN SSD detector.
      2. Detect hands/skin regions via HSV segmentation.
      3. For each face: preprocess → classify → annotate.
      4. Check overlap with hands (Occlusion)
      5. Return the results.

    Parameters
    ----------
    frame    : np.ndarray          — BGR image/frame.
    face_net : cv2.dnn_Net         — The loaded DNN face detector.
    model    : keras.Model or None

    Returns
    -------
    annotated_frame : np.ndarray — Frame with boxes and labels drawn.
    face_count      : int        — Number of faces detected.
    no_mask_found   : bool       — True if at least one face has NO MASK.
    occlusion_found : bool       — True if at least one face is occluded by a hand.
    """
    # Work on a copy so the original frame is not mutated
    annotated_frame = frame.copy()

    # Detect faces using the robust DNN detector
    faces = detect_faces(frame, face_net)
    face_count = len(faces)
    no_mask_found = False
    occlusion_found = False

    for (x, y, w, h) in faces:
        box_face = (x, y, w, h)

        # ── Occlusion: check only inside each face’s halo zone ──────────────────
        # This prevents walls/backgrounds from ever being considered.
        is_occluded, hand_boxes = detect_hand_occlusion(frame, box_face)

        if is_occluded:
            occlusion_found = True
            # Draw confirmed hand box(es) in orange
            for (hx, hy, hw, hh) in hand_boxes:
                cv2.rectangle(annotated_frame, (hx, hy), (hx + hw, hy + hh), COLOR_OCCLUDE, 2)
                lbl_y = hx if hy - 8 < 0 else hy - 5
                cv2.putText(annotated_frame, "HAND", (hx, hy - 5),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, COLOR_OCCLUDE, 2)

        # ── Mask classification ──────────────────────────────────────────────────
        face_roi = frame[y:y + h, x:x + w]

        if model is not None:
            face_input        = preprocess_face(face_roi)
            label, confidence = classify_face(face_input, model)
            color = COLOR_MASK if label == "with_mask" else COLOR_NO_MASK
            display_label = "Mask" if label == "with_mask" else "No Mask"
            if label == "without_mask":
                no_mask_found = True
        else:
            display_label = "Face Detected"
            confidence    = 1.0
            color         = (255, 165, 0)   # Orange (detection-only mode)

        if is_occluded:
            display_label += " [OCCLUDED]"

        draw_annotation(annotated_frame, x, y, w, h, display_label, confidence, color)

    return annotated_frame, face_count, no_mask_found, occlusion_found


# =============================================================================
# MODE A — REAL-TIME WEBCAM DETECTION
# =============================================================================

def webcam_mode(face_net, model, output_dir):
    """
    Open the default webcam and perform real-time face-mask detection.

    Controls
    --------
    ESC — Exit webcam mode and return to the main menu.
    S   — Capture and save the current annotated frame to output_dir.

    Parameters
    ----------
    face_net     : cv2.dnn_Net
    model        : keras.Model or None
    output_dir   : str — Absolute path to the output directory.
    """
    print("\n[INFO] Starting webcam mode ...")
    print("  Press  ESC  to exit webcam mode.")
    print("  Press  S    to capture and save the current frame.\n")

    # Open the default camera (index 0)
    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        print("[ERROR] Could not access the webcam.")
        print("  Please check that the camera is connected and not in use by another application.")
        return

    # ── FPS tracking ─────────────────────────────────────────────────────────
    fps         = 0
    frame_count = 0
    start_time  = time.time()

    # Store most-recent processed frame so 'S' always saves annotated output
    last_processed = None

    # ── Alert tracking ────────────────────────────────────────────────────────
    no_mask_start_time = None
    last_alert_time    = 0.0
    global _session_violations
    
    # ── Occlusion Alert tracking ──────────────────────────────────────────────
    last_occlusion_alert_time = 0.0
    global _session_occlusions

    while True:
        ret, frame = cap.read()

        if not ret or frame is None:
            print("[WARNING] Failed to grab a frame from the webcam. Retrying ...")
            continue

        # ── Process the frame ─────────────────────────────────────────────────
        processed_frame, face_count, no_mask_found, occlusion_found = detect_mask(frame, face_net, model)

        # ── Alert Logic ───────────────────────────────────────────────────────
        current_time = time.time()
        
        # 1. Mask Violation Logic
        if no_mask_found:
            if no_mask_start_time is None:
                no_mask_start_time = current_time
            else:
                elapsed_violation = current_time - no_mask_start_time
                
                # Check if threshold crossed
                if elapsed_violation >= ALERT_THRESHOLD_SECONDS:
                    # Draw Visual Alert
                    cv2.putText(
                        processed_frame, "ALERT: NO MASK DETECTED",
                        (20, 70), cv2.FONT_HERSHEY_DUPLEX, 1.0, (0, 0, 255), 3, cv2.LINE_AA
                    )
                    
                    # Check Cooldown for sound and auto-save
                    if current_time - last_alert_time > ALERT_COOLDOWN_SECONDS:
                        play_alert_sound()
                        _session_violations += 1
                        print(f"\n[ALERT] No Mask Violation detected! Total: {_session_violations}")
                        save_output_image(processed_frame, output_dir, prefix="violation")
                        last_alert_time = current_time
        else:
            # Reset timer if everyone is complying or no faces detected
            no_mask_start_time = None
            
        # 2. Occlusion Violation Logic (Independent, triggers if occlusion occurs)
        if occlusion_found:
            # Draw distinct Visual Alert for occlusion (rendered lower than mask alert if both happen)
            cv2.putText(
                processed_frame, "WARNING: Remove Hand from Face",
                (20, 110), cv2.FONT_HERSHEY_DUPLEX, 0.8, COLOR_OCCLUDE, 2, cv2.LINE_AA
            )
            
            if current_time - last_occlusion_alert_time > OCCLUSION_COOLDOWN_SECONDS:
                play_occlusion_alert()
                _session_occlusions += 1
                print(f"\n[ALERT] Face Occlusion detected! Total: {_session_occlusions}")
                save_output_image(processed_frame, output_dir, prefix="occlusion")
                last_occlusion_alert_time = current_time

        # ── FPS calculation ───────────────────────────────────────────────────
        frame_count += 1
        elapsed = time.time() - start_time
        if elapsed >= 1.0:
            fps         = frame_count / elapsed
            frame_count = 0
            start_time  = time.time()

        # ── Overlay: FPS, face count, violations, occlusions ───────────────────
        overlay_text = f"FPS: {fps:.1f}  | Faces: {face_count}  | Violations: {_session_violations}  | Occl: {_session_occlusions}"
        cv2.putText(
            processed_frame, overlay_text,
            (10, 25),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.60,
            (0, 255, 255),   # Cyan text
            2,
            cv2.LINE_AA
        )

        # ── Controls hint overlay ─────────────────────────────────────────────
        cv2.putText(
            processed_frame, "ESC: Exit  |  S: Save Frame",
            (10, processed_frame.shape[0] - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.50,
            (200, 200, 200),
            1,
            cv2.LINE_AA
        )

        # Keep a reference to the annotated frame (used when 'S' is pressed)
        last_processed = processed_frame.copy()

        # ── Display ───────────────────────────────────────────────────────────
        cv2.imshow("Webcam Mask Detection", processed_frame)


        # ── Key handling ──────────────────────────────────────────────────────
        key = cv2.waitKey(1) & 0xFF

        if key == 27:  # ESC
            print("[INFO] ESC pressed — exiting webcam mode.")
            break

        elif key == ord('s') or key == ord('S'):
            # Save the fully annotated (processed) frame — not the raw input
            if last_processed is not None:
                saved = save_output_image(last_processed, output_dir, prefix="webcam")
                if saved:
                    # Provide visual flash feedback on screen
                    flash = np.ones(processed_frame.shape, dtype="uint8") * 255
                    cv2.imshow("Webcam Mask Detection", flash)
                    cv2.waitKey(50)
            else:
                print("[WARNING] No frame available to save yet.")

    # Release resources
    cap.release()
    cv2.destroyAllWindows()


# =============================================================================
# MODE B — STATIC IMAGE UPLOAD DETECTION
# =============================================================================

def image_mode(face_net, model, output_dir):
    """
    Load a user-specified image file and perform face-mask detection on it.
    The processed (fully annotated) result is automatically saved to output_dir
    using a timestamp-based filename.

    Parameters
    ----------
    face_net     : cv2.dnn_Net
    model        : keras.Model or None
    output_dir   : str — Absolute path to the output directory.
    """
    print("\n[INFO] Image Upload Mode")
    print("  Enter the full file path of the image (e.g., C:\\images\\photo.jpg)")
    image_path = input("  Image path: ").strip().strip('"').strip("'")

    # ── Validate the file path ────────────────────────────────────────────────
    if not image_path:
        print("[ERROR] No path entered. Returning to main menu.")
        return

    if not os.path.isfile(image_path):
        print(f"[ERROR] File not found: '{image_path}'")
        print("  Please check the path and try again.")
        return

    # ── Load the image ────────────────────────────────────────────────────────
    frame = cv2.imread(image_path)

    if frame is None:
        print(f"[ERROR] Could not read the image at '{image_path}'.")
        print("  The file may be corrupted or in an unsupported format.")
        return

    print(f"[INFO] Image loaded: {frame.shape[1]}x{frame.shape[0]} pixels")

    # ── Run detection pipeline ────────────────────────────────────────────────
    processed_frame, face_count, no_mask_found, occlusion_found = detect_mask(frame, face_net, model)

    # ── Face count and Alert overlay ──────────────────────────────────────────
    summary_text = f"Faces Detected: {face_count}"
    cv2.putText(
        processed_frame, summary_text,
        (10, 25),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.75,
        (0, 255, 255),
        2,
        cv2.LINE_AA
    )

    if no_mask_found:
        print("[ALERT] No Mask Violation detected in uploaded image!")
        play_alert_sound()
        cv2.putText(
            processed_frame, "ALERT: NO MASK DETECTED",
            (20, 70),
            cv2.FONT_HERSHEY_DUPLEX,
            1.0,
            (0, 0, 255),
            3,
            cv2.LINE_AA
        )
        
    if occlusion_found:
        print("[ALERT] Face Occlusion detected in uploaded image!")
        play_occlusion_alert()
        cv2.putText(
            processed_frame, "WARNING: Remove Hand from Face",
            (20, 110),
            cv2.FONT_HERSHEY_DUPLEX,
            0.8,
            COLOR_OCCLUDE,
            2,
            cv2.LINE_AA
        )

    print(f"[INFO] Detection complete. Faces found: {face_count}")

    # ── Automatically save the annotated result to the output folder ──────────
    # Uses timestamp filename: output_YYYYMMDD_HHMMSS.jpg
    save_output_image(processed_frame, output_dir, prefix="output")

    # ── Display ───────────────────────────────────────────────────────────────
    cv2.imshow("Image Mask Detection", processed_frame)
    print("[INFO] Press any key in the image window to close it.")
    cv2.waitKey(0)
    cv2.destroyAllWindows()


# =============================================================================
# MAIN MENU
# =============================================================================

def display_menu():
    """Print the main menu to the console."""
    print("\n" + "=" * 50)
    print("   FACE MASK DETECTION SYSTEM")
    print("=" * 50)
    print("  1. Real-time Webcam Detection")
    print("  2. Image Upload Detection")
    print("  3. Exit Program")
    print("=" * 50)


def get_user_choice():
    """
    Prompt the user to enter a menu choice and validate it.

    Returns
    -------
    str — The valid choice ('1', '2', or '3').
    """
    valid_choices = {'1', '2', '3'}

    while True:
        choice = input("  Enter your choice (1/2/3): ").strip()
        if choice in valid_choices:
            return choice
        else:
            print(f"  [WARNING] Invalid input '{choice}'. Please enter 1, 2, or 3.")


# =============================================================================
# ENTRY POINT
# =============================================================================

def main():
    """
    Program entry point.
    Loads models once, then loops the menu until the user exits.
    """
    print("\n" + "=" * 50)
    print("   Initialising Face Mask Detection System ...")
    print("=" * 50)

    # Load models once before entering the menu loop (efficient)
    face_net = load_face_detector()
    model    = load_mask_model()

    # Ensure the output directory exists before any mode is run
    output_dir = setup_output_directory()

    # Main menu loop
    while True:
        display_menu()
        choice = get_user_choice()

        if choice == '1':
            webcam_mode(face_net, model, output_dir)

        elif choice == '2':
            image_mode(face_net, model, output_dir)

        elif choice == '3':
            # Print a session summary before exiting
            print("\n" + "=" * 50)
            print(f"  Session Summary")
            print(f"  Total images saved : {_session_save_count}")
            if _session_save_count > 0:
                print(f"  Saved to folder    : {output_dir}")
            print("=" * 50)
            print("[INFO] Exiting the Face Mask Detection System. Goodbye!\n")
            break


# Guard: only run when executed directly, not when imported as a module
if __name__ == "__main__":
    main()
