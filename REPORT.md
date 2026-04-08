# Face Mask & Occlusion Detection System — Project Report

**Course:** Computer Vision (6th Semester)
**Project Title:** Face Mask & Occlusion Detection System (Webcam + Image Upload)
**Language / Framework:** Python · OpenCV · TensorFlow/Keras · MobileNetV2

---

## 1. Problem Statement

The global COVID-19 pandemic highlighted a critical public health challenge: ensuring that individuals in high-traffic environments such as hospitals, universities, airports, and shopping centres comply with mandatory face mask regulations. Manual monitoring of compliance is labour-intensive, error-prone, and impractical at scale. Furthermore, people may attempt to evade automated monitoring systems by covering the camera view with their hand or deliberately obscuring their face. There is therefore a pressing need for an intelligent, automated system that can:

- Detect whether each person in a camera view is wearing a face mask.
- Detect when a person is deliberately or accidentally covering their face with their hand.
- Issue immediate real-time visual and audio alerts for both types of violations.
- Operate reliably across varied lighting conditions, skin tones, and environments without requiring expensive GPU hardware.

---

## 2. Problem Solution/Objectives of the Proposed System

The proposed system addresses the above challenges through a two-tier intelligent monitoring pipeline. The first tier employs a state-of-the-art Deep Neural Network face detector combined with a fine-tuned Convolutional Neural Network (CNN) to perform high-accuracy mask classification on every detected face. The second tier implements a novel proximity-zone skin segmentation algorithm that examines only the spatial region immediately surrounding each face to detect when a hand is covering it — completely eliminating false positives from walls and backgrounds.

### 2.1 Objectives

1. To accurately detect all human faces in a real-time video stream or static image, even when partially occluded by a face mask, using the OpenCV DNN ResNet-10 SSD detector.
2. To classify each detected face as **"Mask"** or **"No Mask"** using a fine-tuned MobileNetV2 CNN achieving greater than 99% accuracy.
3. To detect face occlusion by a hand using a proximity-zone YCrCb skin segmentation technique that looks only within a spatial halo around each face, preventing background false positives.
4. To provide independent, distinguishable alerts for each violation type — a single sustained beep for no-mask violations and a distinct high-pitched double-beep for hand occlusion — so operators can identify the type of violation audibly.
5. To support both real-time webcam monitoring and static image upload modes.
6. To log and automatically save photographic evidence of every violation to a timestamped output directory.

---

## 3. Related System Analysis/Literature Review

Early face mask detection systems relied on classical **Haar Cascade Classifiers**, which slide a set of precomputed pixel-contrast features over an image. While fast, Haar Cascades are fundamentally brittle when significant portions of the face (nose, mouth) are occluded by a mask, causing them to miss detections entirely.

More recent work adopted **Deep Learning-based detectors** such as Single Shot MultiBox Detectors (SSD) using ResNet backbones. These models learn holistic face representations (eye region, skull contour, forehead) that remain discriminative even under occlusion, solving the mask-detection blind spot of Haar Cascades.

For mask classification, **Transfer Learning** from large-scale image recognition models (particularly MobileNetV2 pre-trained on ImageNet) has become the industry standard. MobileNetV2's use of Depthwise Separable Convolutions makes it optimally lightweight for real-time edge deployment without a GPU.

For skin detection, research consistently shows that the **YCrCb colour space** outperforms HSV under variable indoor lighting because it separates luminance (Y) from chrominance (Cr, Cb), making the Cr and Cb thresholds relatively invariant to brightness changes caused by webcam auto-exposure adjustments.

---

## 4. Vision Statement

To provide institutions, organisations, and public safety authorities with an intelligent, automated, real-time monitoring system capable of detecting both face mask non-compliance and deliberate face obstruction — enabling proactive, hands-free enforcement of health and safety protocols with minimal human intervention.

---

## 5. Scope

The system is scoped to process visual input from a directly connected webcam or a user-supplied static image file. It operates entirely on local CPU hardware without requiring cloud connectivity or dedicated GPU acceleration. The system performs detection and classification tasks only — it does **not** perform biometric identification (it cannot determine who a person is), does **not** retain any surveillance footage or personal data, and does **not** integrate with external databases or notification systems. Its output is limited to annotated visual feedback on-screen and timestamped JPEG images saved to a local output folder.

---

## 6. Modules

### 6.1 Module 1: Face Detection & Mask Classification

This is the core detection module. It ingests each raw BGR video frame from the webcam (or a loaded image file) and passes it through the OpenCV DNN module using a pre-loaded ResNet-10 SSD neural network. The model produces a list of bounding boxes with associated confidence scores for all human faces in the frame. Only detections exceeding a 50% confidence threshold are retained. Each detected face region-of-interest (ROI) is then cropped, resized to 224×224 pixels, converted from BGR to RGB, and normalised using MobileNetV2's `preprocess_input` function (scaling pixel values to the range [−1, 1]). This preprocessed tensor is passed to the fine-tuned MobileNetV2 CNN which outputs a softmax probability vector. The class with the highest probability determines whether the label is **"Mask"** (green bounding box) or **"No Mask"** (red bounding box), displayed with the confidence percentage overlaid on the frame.

### 6.2 Module 2: Face Occlusion (Hand) Detection

This independent module runs in parallel with Module 1 for every detected face. Rather than scanning the entire frame for skin-coloured regions (which would catch walls and furniture), it computes an asymmetric **proximity halo** around each face: 80% of the face width expanded to the left and right, 50% above, and only 15% below the chin (to avoid detecting the neck). Inside this halo patch, the face region itself is zeroed out. A **YCrCb skin mask** is then computed on the remaining pixels and cleaned with morphological operations. Surviving contours are passed through four sequential guards: a minimum and maximum area gate (to eliminate noise and body-sized blobs), a centroid-Y gate (to reject neck/shoulder skin below the chin), an aspect ratio gate (to reject thin shadows), and an IoU overlap gate (to ensure the skin blob is actually touching the face, not merely nearby). If a contour passes all guards, it is confirmed as a hand and triggers the occlusion alert.

### 6.3 Module 3: Alert & Output Management

This module manages all user-facing feedback and evidence logging. It maintains independent state timers for two distinct violation types. For **No Mask** violations, it draws a red "ALERT: NO MASK DETECTED" banner and plays a single 1000 Hz beep (500 ms) after a 2.5-second sustained violation, with a 5-second cooldown to prevent alarm fatigue. For **Hand Occlusion** violations, it draws an orange "WARNING: Remove Hand from Face" banner and plays a higher-pitched double-beep (1500 Hz, 200 ms × 2) with a 3-second cooldown. Both violations are independently tracked, their counts are displayed persistently in the on-screen HUD, and each violation automatically saves a timestamped annotated JPEG snapshot (prefixed `violation_` or `occlusion_`) to the output directory as evidence.

---

## 7. System Limitations/Constraints

1. **Skin Tone Sensitivity:** The YCrCb skin segmentation uses a fixed numerical threshold range. In extreme lighting conditions (very dark environments, strong coloured stage lighting, or heavy sunlight through a window), the Cr/Cb values of skin may shift outside the defined thresholds, temporarily reducing occlusion detection sensitivity.
2. **Single-Camera Constraint:** The system processes the feed from a single camera only. Side-on viewing angles that do not clearly present the face to the camera will reduce face detection confidence or cause the face to be missed entirely.
3. **No Identity Tracking:** The system cannot identify who a specific person is. It only detects and classifies faces within the current frame with no persistent tracking across time.
4. **CPU-Only Performance:** While MobileNetV2 is optimised for CPU inference, processing 1080p webcam feeds may cause frame rate drops on lower-end hardware. 720p is the recommended maximum resolution for smooth real-time performance.

---

## 8. Tools and Technologies

| Tool / Library       | Version | Purpose                                                        |
|----------------------|---------|----------------------------------------------------------------|
| **Python**           | 3.11+   | Core programming language                                      |
| **OpenCV (cv2)**     | 4.x     | DNN face detection, image I/O, HSV/YCrCb conversion, drawing  |
| **NumPy**            | 1.x     | Array operations, blob construction, mask arithmetic           |
| **TensorFlow/Keras** | 2.x     | Loading and running the fine-tuned MobileNetV2 CNN model       |
| **scikit-learn**     | 1.x     | Label binarization and train/test split during model training  |
| **winsound**         | stdlib  | Asynchronous audio alerts (Windows only)                       |

---

## 10. Module Based Work Division

| Module | Responsibilities |
|--------|-----------------|
| **Module 1** — Face Detection & Mask Classification | Integrating the OpenCV DNN ResNet-10 SSD loader, constructing image blobs, extracting face bounding boxes, implementing the YCrCb + RGB preprocessing pipeline, loading the MobileNetV2 model, running inference and mapping softmax outputs to class labels. |
| **Module 2** — Face Occlusion Detection | Designing the asymmetric proximity-halo geometry, implementing the YCrCb-based skin mask, coding the four-guard contour filtering pipeline (area, centroid-Y, aspect ratio, IoU), and returning confirmed hand bounding boxes and occlusion status per face. |
| **Module 3** — Alert & Output Management | Building independent alert state machines for mask and occlusion violations with separate timers, sounds, and cooldowns; implementing the on-screen HUD overlay; wiring the auto-save mechanism with timestamped filenames; and handling both webcam loop and image upload modes. |

---

## 9. Viva Preparation — Questions & Answers

### SECTION A: General Computer Vision

**Q1. What is Computer Vision?**
**A.** Computer Vision is a branch of Artificial Intelligence that enables machines to interpret and understand visual data from the world — images, video, or live camera streams. It aims to replicate the capability of the human visual system using algorithms. Tasks include object detection (finding where something is), classification (what it is), segmentation (pixel-level labeling), and pose estimation. In this project, we use it to detect faces and classify whether they are wearing a mask.

---

**Q2. What is the difference between Image Processing and Computer Vision?**
**A.** Image Processing applies mathematical transformations to images (e.g., blurring, thresholding, edge detection) to produce a modified or cleaner image. It does not "understand" the content. Computer Vision goes a step further — it extracts semantic meaning from images, such as identifying that a blob of pixels represents a human face. This project uses both: image processing for skin mask cleanup (morphological operations) and computer vision for face detection and mask classification.

---

**Q3. What is a Convolutional Neural Network (CNN)?**
**A.** A CNN is a deep learning architecture specifically designed to process image data. It contains:
- **Convolutional layers** — apply learned filters that slide over the image to detect features like edges, curves, and textures.
- **Pooling layers** — reduce spatial dimensions (downsampling), making the network invariant to small translations.
- **Fully connected layers** — combine extracted features to make a final classification decision.
CNNs are superior to traditional methods because they learn which features matter directly from data, rather than requiring manual feature engineering.

---

### SECTION B: Face Detection

**Q4. Why did you use the OpenCV DNN ResNet-10 SSD face detector instead of Haar Cascades?**
**A.** Haar Cascade classifiers rely on detecting the contrast between specific facial structures — bright eye regions vs dark eye sockets, bright nose bridge vs darker cheeks. When the lower half of a face is covered by a surgical mask, these contrast patterns are destroyed and Haar Cascades frequently fail to detect the face at all. This makes them completely unsuitable for a mask detection system.

The **SSD ResNet-10** detector uses a deep convolutional neural network to analyse the entire facial structure holistically — it looks at foreheads, eye contours, and the overall shape of the head. This makes it robust to heavy occlusion, detecting faces correctly even when the nose and mouth are completely covered.

---

**Q5. What does `cv2.dnn.blobFromImage` do?**
**A.** It prepares an image for input into a Deep Neural Network by:
1. Resizing the image to the network's required input size (300 × 300 for the SSD detector).
2. Subtracting mean BGR pixel values `(104.0, 177.0, 123.0)` to normalise lighting/colour bias.
3. Returning a 4D tensor (blob) with shape `(1, 3, H, W)` as required by the DNN module.
This blob is what gets fed into `face_net.setInput()` before calling `face_net.forward()`.

---

**Q6. What is the SSD (Single Shot MultiBox Detector) architecture?**
**A.** SSD is a real-time object detection framework that makes predictions in a single forward pass (hence "Single Shot"), unlike older two-stage detectors like R-CNN. It uses a base convolutional network (ResNet-10 in our case) to extract feature maps at multiple scales and simultaneously predicts:
- **Bounding box offsets** — where each object is.
- **Class confidence scores** — what the object is.
Multiple anchors (default boxes) at each spatial location allow it to detect objects of different sizes. We filter results using a 50% confidence threshold.

---

### SECTION C: Mask Classification (CNN / Transfer Learning)

**Q7. What is Transfer Learning and why did you use MobileNetV2?**
**A.** Transfer Learning takes a neural network pre-trained on a large dataset (MobileNetV2 trained on ImageNet with 1.2 million images across 1000 categories) and repurposes it for a new, smaller task. The pre-trained layers already know how to detect edges, textures, and shapes — universal visual features. We "freeze" these layers and only train a small custom classification head (Dense 128 → Dropout → Dense 2 Softmax) on our mask dataset.

**MobileNetV2** was specifically chosen because it uses **Depthwise Separable Convolutions**, which factorize a standard convolution into a depthwise convolution and a pointwise convolution, reducing computation by up to 8–9× compared to standard convolutions. This makes it fast enough to run in real-time on a CPU without a GPU.

---

**Q8. What is the preprocessing pipeline for the face ROI before classification?**
**A.** The pipeline ensures the face crop matches exactly what the model was trained on:
1. `cv2.resize(face_roi, (224, 224))` — resize to MobileNetV2's required input.
2. `cv2.cvtColor(face_rgb, cv2.COLOR_BGR2RGB)` — convert from OpenCV's BGR to RGB (the model was trained on RGB images).
3. `preprocess_input(face_rgb)` — apply MobileNetV2's specific normalization, scaling pixels from [0, 255] to [−1.0, 1.0].
4. `np.expand_dims(face, axis=0)` — add a batch dimension to get shape `(1, 224, 224, 3)`.

> **Critical bug that was fixed:** An earlier version of this project skipped steps 2 and 3, dividing by 255 instead. This caused the model to see a completely wrong colour space (BGR instead of RGB) and wrong numeric range (0–1 instead of −1 to 1), which caused bearded faces and people with certain skin tones to always be classified as "Mask" regardless of reality.

---

**Q9. What does the Softmax function output and how do you interpret it?**
**A.** Softmax is the final activation function in the classification head. It takes the raw network output scores (logits) and converts them into a probability distribution where all values sum to exactly 1.0. For example: `[0.97, 0.03]` means 97% confidence it is "with_mask" and 3% confidence it is "without_mask". We take `np.argmax()` to get the predicted class index, and the corresponding probability is displayed as the confidence score on the bounding box label.

---

**Q10. What is Dropout and why is it used in the model?**
**A.** Dropout is a regularization technique used during training. With `Dropout(0.5)`, each neuron in the layer has a 50% chance of being randomly disabled (set to zero) in each training step. This prevents the network from memorizing the training data (overfitting) by forcing it to learn distributed, redundant representations that are robust to the loss of any individual neuron. Dropout is only active during training — during inference, all neurons are active.

---

**Q11. How was the model trained?**
**A.** The `train_model.py` script:
1. Downloads the public Face Mask Detection dataset (~3,800 images) from GitHub.
2. Preprocesses all images (resize, BGR→RGB, `preprocess_input`).
3. Encodes labels with `LabelBinarizer` and converts to one-hot with `to_categorical`.
4. Splits data 80/20 into training and test sets.
5. Builds MobileNetV2 with frozen base + custom trainable head.
6. Trains with `ImageDataGenerator` data augmentation (rotation, zoom, flip, shift) for 5 epochs.
7. Saves the model as `mask_detector.h5`.

---

### SECTION D: Face Occlusion Detection

**Q12. What is the face occlusion detection feature and why was it added?**
**A.** Face occlusion detection identifies when a person deliberately or accidentally covers their face with their hand. Without this feature, a person could evade the mask detection system simply by raising their hand to block the camera's view of their face. By detecting hand presence near the face, the system becomes significantly harder to circumvent and provides an additional layer of monitoring.

---

**Q13. Why can't you just use HSV skin detection across the whole frame?**
**A.** Simple HSV thresholding across the entire frame produces massive false positives in real environments. Warm-coloured walls, wooden furniture, beige floors, and certain clothing colours all fall within common skin HSV ranges. You cannot distinguish a wall from a hand using colour alone when both have similar hues. The only reliable approach is to restrict where you look for skin — specifically to the region physically adjacent to a detected face, where a hand must be if it is covering the face.

---

**Q14. Explain the Proximity Halo / Periface Zone approach.**
**A.** Instead of scanning the entire frame, the system computes an asymmetric bounding zone around each detected face:
- **80% of face width** expanded to the left and right — hands approach from the sides.
- **50% of face height** expanded above the face — hands can come from above.
- **Only 15% of face height** below the chin — the neck is skin-colored but is not a hand.

Only pixels within this halo are examined for skin color. The face itself is then zeroed out inside the patch. This means distant walls and backgrounds are entirely outside the search area — they are physically impossible to trigger the alert.

---

**Q15. Why did you use YCrCb instead of HSV for skin detection?**
**A.** YCrCb separates the **luminance** (Y channel — brightness) from the **chrominance** (Cr — red difference, Cb — blue difference). Since the Cr and Cb channels are independent of brightness, the skin thresholds remain stable even when camera exposure changes. This makes it far more robust for indoor webcam use where auto-exposure is constantly adjusting.

HSV encodes colour information partly in the Hue channel, which is sensitive to lighting direction and saturation level — causing skin to "drift" out of the defined hue range under shadow or artificial light.

---

**Q16. Explain the four-guard contour filtering pipeline used to confirm a hand.**
**A.** After extracting contours from the skin mask in the halo zone, each contour must pass four sequential guards to be confirmed as a hand:

| Guard | Check | Purpose |
|-------|-------|---------|
| **Guard 0a — Minimum Area** | Contour must be ≥ 8% of face area | Eliminates tiny noise blobs |
| **Guard 0b — Maximum Area** | Contour must be ≤ 1.8× face area | Rejects neck, shoulder, torso blobs which are far too large |
| **Guard 1 — Centroid-Y** | Centre of contour must not be below chin × 1.10 | Rejects neck/chest skin positioned below the jawline |
| **Guard 2 — Aspect Ratio** | Width/Height must be between 0.18 and 4.0 | Rejects thin shadows and horizontal streaks |
| **Guard 3 — Outside Fraction** | ≥ 25% of hand bounding box must be outside the face box | Prevents face skin remnants from triggering |
| **Guard 4 — Face Overlap** | Must cover ≥ 5% of the face box area | Ensures hand is actually touching the face, not just nearby |

Only a contour passing all guards is confirmed as a hand occlusion.

---

**Q17. How are the two alert systems kept independent from each other?**
**A.** Each alert system has completely separate state variables:
- **Mask Alert:** `no_mask_start_time`, `last_alert_time`, `_session_violations`
- **Occlusion Alert:** `last_occlusion_alert_time`, `_session_occlusions`

They run in sequence in the main loop — the mask check runs first, then the occlusion check — but neither can reset or block the other's timers. If both are true simultaneously, both warnings are displayed (mask alert on line Y=70, occlusion alert on line Y=110) and both sounds play in separate daemon threads so neither blocks the other.

---

**Q18. How are the two beep sounds different?**
**A.**

| Violation | Sound | Pattern |
|-----------|-------|---------|
| No Mask | `winsound.Beep(1000, 500)` | Single, lower-pitched, long beep (1000 Hz, 0.5 seconds) |
| Hand Occlusion | `winsound.Beep(1500, 200)` × 2 | Double, high-pitched, short beeps (1500 Hz, 0.2s + 0.2s) |

The difference in frequency (1000 Hz vs 1500 Hz) and rhythm (one long vs two short) makes them immediately distinguishable to an operator without looking at the screen.

---

### SECTION E: System Architecture

**Q19. What does the full real-time pipeline look like for one webcam frame?**
**A.**
```
1. cap.read()                   → raw BGR frame from camera
2. detect_faces(frame)          → list of face bounding boxes (DNN SSD)
3. For each face:
   a. detect_hand_occlusion()   → check halo zone for hand (YCrCb)
   b. preprocess_face(roi)      → resize, RGB, normalize [-1,1]
   c. model.predict()           → softmax output [P_mask, P_no_mask]
   d. draw_annotation()         → bounding box + label on frame
4. Alert Logic:
   a. Mask timer check          → red banner + 1000Hz beep if threshold crossed
   b. Occlusion check           → orange banner + 1500Hz double beep if detected
5. HUD overlay                  → FPS, face count, violation counters
6. cv2.imshow()                 → display annotated frame
```

---

**Q20. What is morphological opening and closing and why are they used?**
**A.**
- **Morphological Opening** (Erode then Dilate): Removes small bright noise blobs from a binary mask without significantly altering larger shapes. Used to clean up random skin-colored specks in the halo.
- **Morphological Closing** (Dilate then Erode): Fills small dark holes within a detected skin region. Used to ensure a hand contour is a solid blob rather than having gaps caused by rings, shadows, or knuckles breaking the skin mask.

Both operations use an elliptical structuring element, which is more natural for organic skin shapes than a square kernel.

---

**Q21. What is the output directory and what gets saved there?**
**A.** All saved images go to the `output/` folder (created automatically on first run). Three types of files are saved:
- **`webcam_YYYYMMDD_HHMMSS.jpg`** — manually saved by pressing `S` key.
- **`violation_YYYYMMDD_HHMMSS.jpg`** — auto-saved when a No Mask alert fires.
- **`occlusion_YYYYMMDD_HHMMSS.jpg`** — auto-saved when a Hand Occlusion alert fires.

All files include the full visual annotations (bounding boxes, labels, banners) so the saved image serves as a standalone evidence record.

---

*End of Report & Viva Notes*
