# 📚 Viva Notes — Face Mask & Occlusion Detection System
### Complete Walkthrough of Every Concept Used in This Project

---

## TABLE OF CONTENTS
1. [What is Computer Vision?](#1-what-is-computer-vision)
2. [How Cameras & Images Work Digitally](#2-how-cameras--images-work-digitally)
3. [Color Spaces — BGR, RGB, HSV, YCrCb](#3-color-spaces--bgr-rgb-hsv-ycrcb)
4. [OpenCV Fundamentals](#4-opencv-fundamentals)
5. [Face Detection — Haar Cascades vs DNN](#5-face-detection--haar-cascades-vs-dnn)
6. [The SSD ResNet-10 Face Detector](#6-the-ssd-resnet-10-face-detector)
7. [What is a Neural Network?](#7-what-is-a-neural-network)
8. [Convolutional Neural Networks (CNN)](#8-convolutional-neural-networks-cnn)
9. [Transfer Learning](#9-transfer-learning)
10. [MobileNetV2 Architecture](#10-mobilenetv2-architecture)
11. [Preprocessing Pipeline — The Critical Steps](#11-preprocessing-pipeline--the-critical-steps)
12. [The BGR Bug — What Went Wrong and How It Was Fixed](#12-the-bgr-bug--what-went-wrong-and-how-it-was-fixed)
13. [Model Training — train_model.py Walkthrough](#13-model-training--train_modelpy-walkthrough)
14. [Data Augmentation](#14-data-augmentation)
15. [Softmax, ArgMax, and Confidence Scores](#15-softmax-argmax-and-confidence-scores)
16. [Dropout and Regularization](#16-dropout-and-regularization)
17. [Face Occlusion Detection — Full Walkthrough](#17-face-occlusion-detection--full-walkthrough)
18. [YCrCb Color Space — Why It Beats HSV](#18-ycrcb-color-space--why-it-beats-hsv)
19. [Morphological Operations](#19-morphological-operations)
20. [Contour Detection and Filtering](#20-contour-detection-and-filtering)
21. [Bounding Box Math and IoU](#21-bounding-box-math-and-iou)
22. [The Alert System — Design and Threading](#22-the-alert-system--design-and-threading)
23. [The Main Detection Pipeline — Frame by Frame](#23-the-main-detection-pipeline--frame-by-frame)
24. [Output Management and Evidence Saving](#24-output-management-and-evidence-saving)
25. [Performance — Why the System is Real-Time](#25-performance--why-the-system-is-real-time)

---

## 1. What is Computer Vision?

Computer Vision (CV) is a field of Artificial Intelligence that gives machines the ability to see and interpret the visual world. Just like the human brain processes signals from the eyes to understand what it is looking at, a computer vision system processes arrays of pixel values to extract meaning.

**Key tasks in Computer Vision:**
- **Image Classification** — "What is in this image?" (e.g., cat or dog?)
- **Object Detection** — "Where is the object AND what is it?" (bounding box + label)
- **Semantic Segmentation** — "Which pixel belongs to which class?"
- **Face Recognition** — "Whose face is this?"
- **Pose Estimation** — "What is the posture of this person's body?"

**In this project, we use:**
- **Object Detection** → find where all faces are in the frame
- **Image Classification** → for each face, is it "Mask" or "No Mask"?
- **Skin Segmentation** → is there hand-colored skin in the region around the face?

**Why is CV hard?** A computer sees an image as nothing more than a grid of numbers. It has no concept of "face" or "hand" natively. All that understanding must be learned from data using machine learning.

---

## 2. How Cameras & Images Work Digitally

A digital camera sensor captures light intensity for each pixel at three wavelengths: Red, Green, and Blue. This produces a 3D array of numbers:

```
Image Shape: (Height, Width, 3)
Example:     (480, 640, 3) = 480 rows × 640 columns × 3 color channels
```

Each value is an integer between 0 and 255:
- `0` = no light (black) for that channel
- `255` = maximum light (fully saturated) for that channel

**Pixel example:**
```
pixel = [B=120, G=80, R=200]   <- reddish pixel in OpenCV BGR format
```

**OpenCV stores images in BGR order**, not RGB. This is a historical decision that trips up beginners constantly and was the source of the critical bug fixed in this project.

**Video** is simply a stream of such images (frames) displayed rapidly:
- 30 FPS = 30 full images per second
- Our webcam loop uses `cap.read()` to grab one frame at a time and process it

---

## 3. Color Spaces — BGR, RGB, HSV, YCrCb

A color space is a mathematical model for representing color. Different spaces are useful for different tasks.

### 3.1 BGR (OpenCV Default)
- B = Blue, G = Green, R = Red
- Each channel: 0-255
- Standard for OpenCV: every `cv2.imread()` and `cap.read()` returns BGR
- NOT what neural networks trained in Python/Keras expect (they expect RGB)

### 3.2 RGB
- Same idea, but channel order is reversed: R, G, B
- TensorFlow, PIL, and most deep learning frameworks use RGB
- Converting: `cv2.cvtColor(img, cv2.COLOR_BGR2RGB)`

### 3.3 HSV (Hue, Saturation, Value)
- H = Hue (the actual color, 0-179 in OpenCV) e.g., red, blue, green
- S = Saturation (how vivid, 0-255) — grey vs pure color
- V = Value (brightness, 0-255) — dark vs light
- Good for isolating specific colors because hue separates color from brightness
- **Problem:** Indoor lighting changes brightness (V) and shifts hue slightly. Skin hue drifts under different bulbs, causing false positives or missed detections. Warm-colored walls fall into the skin hue range.

### 3.4 YCrCb (Luma + Chrominance)
- Y = Luma (brightness, 0-255) — essentially a grayscale version
- Cr = Red chrominance difference (how red the color is relative to gray)
- Cb = Blue chrominance difference (how blue the color is relative to gray)
- **The key insight:** Cr and Cb are INDEPENDENT of brightness (Y). Skin tone Cr and Cb values remain stable whether the room is bright or dim.
- Standard skin range: Cr in [128, 185], Cb in [70, 135]
- Research shows YCrCb is best for skin detection under variable indoor lighting
- **This is why we chose YCrCb** for hand/skin detection in the occlusion feature

**Conversion:** `cv2.cvtColor(bgr_img, cv2.COLOR_BGR2YCrCb)`

---

## 4. OpenCV Fundamentals

OpenCV (Open Source Computer Vision Library) is the industry-standard library for computer vision in Python. Key functions used in this project:

### 4.1 Reading and Displaying
```python
cap = cv2.VideoCapture(0)     # open webcam (index 0 = default camera)
ret, frame = cap.read()       # read one frame; ret=True if success
cv2.imshow("Window", frame)   # display the frame in a named window
cv2.waitKey(1)                # wait 1ms for a keypress (keeps window alive)
cap.release()                 # release the webcam when done
cv2.destroyAllWindows()       # close all cv2 windows
```

### 4.2 Drawing on Frames
```python
# Rectangle: top-left corner, bottom-right corner, color (BGR), thickness
cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)

# Text: image, text, position, font, scale, color, thickness, antialiasing
cv2.putText(frame, "Hello", (10, 30), cv2.FONT_HERSHEY_SIMPLEX,
            1.0, (255, 255, 255), 2, cv2.LINE_AA)
```

### 4.3 Color Conversion
```python
gray  = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
rgb   = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
hsv   = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
ycrcb = cv2.cvtColor(frame, cv2.COLOR_BGR2YCrCb)
```

### 4.4 Resizing and Blurring
```python
resized = cv2.resize(frame, (224, 224))         # resize to 224x224
blurred = cv2.GaussianBlur(frame, (5, 5), 0)   # Gaussian blur, kernel=(5,5)
```

### 4.5 Binary Thresholding (Masks)
```python
# cv2.inRange creates a binary mask: 255 where pixel is in range, 0 elsewhere
lower = np.array([0, 128, 70])
upper = np.array([255, 185, 135])
mask  = cv2.inRange(ycrcb_img, lower, upper)
```

---

## 5. Face Detection — Haar Cascades vs DNN

### 5.1 Haar Cascade Classifiers (Old Method)
Haar Cascades were introduced by Viola and Jones (2001) and were the state-of-the-art face detector for over a decade.

**How they work:**
1. Slide a detection window across the image at multiple scales
2. At each position, compute contrast differences between rectangular regions (Haar features)
3. For example: eyes appear darker than the cheek — this contrast is a Haar feature
4. A series of increasingly strict classifiers (cascade) accepts or rejects each window
5. If a window passes all stages, a face is detected

**Why they fail for mask detection:**
- They rely on contrast between the nose bridge, eyes, and dark areas of the lower face
- When a mask covers the nose and mouth, those contrast patterns disappear completely
- The cascade rejects the window, and the face is not detected at all
- Result: a masked person is invisible to Haar Cascades

**Code (not used in this project):**
```python
face_cascade = cv2.CascadeClassifier('haarcascade_frontalface_default.xml')
gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5)
```

### 5.2 OpenCV DNN Face Detector (Used in This Project)
A deep neural network trained specifically on faces. It looks at the overall face structure — skull contour, forehead, eye region — things that remain visible even when a mask covers the lower face.

**Files required:**
- `deploy.prototxt` — the network architecture definition
- `res10_300x300_ssd_iter_140000.caffemodel` — the trained weights

**Why it beats Haar Cascades:**
- Detects masked faces correctly
- Works at multiple angles
- Much lower false positive rate
- Handles multiple people simultaneously

---

## 6. The SSD ResNet-10 Face Detector

### 6.1 What is SSD?
SSD stands for Single Shot MultiBox Detector. "Single Shot" means it detects all objects in ONE forward pass through the network — no separate region proposal step.

Older detectors like R-CNN used two stages:
1. First pass: generate candidate regions
2. Second pass: classify each region (slow, not real-time)

SSD does both in one pass:
1. Extract feature maps at multiple scales from the image
2. At each spatial location, predict bounding box offsets and class confidence for multiple anchor boxes
3. Post-process: filter by confidence threshold and apply NMS (Non-Maximum Suppression)
This makes it fast enough for real-time use.

### 6.2 How We Use It
```python
# Prepare the image for DNN input
blob = cv2.dnn.blobFromImage(frame, 1.0, (300, 300), (104.0, 177.0, 123.0))
#                                   ^scale  ^resize    ^mean BGR subtraction

face_net.setInput(blob)            # feed the blob
detections = face_net.forward()   # run the network, shape: (1, 1, N, 7)

# detections[0, 0, i] = [image_id, class_id, confidence, x1, y1, x2, y2]
for i in range(detections.shape[2]):
    confidence = detections[0, 0, i, 2]
    if confidence > 0.5:                        # filter weak detections
        box = detections[0, 0, i, 3:7] * np.array([w, h, w, h])
        (startX, startY, endX, endY) = box.astype("int")
```

**blobFromImage explained step by step:**
1. Resize to (300, 300): The SSD network requires exactly 300x300 input
2. Scale factor = 1.0: Multiply all pixel values by 1.0 (no extra scaling)
3. Mean subtraction (104.0, 177.0, 123.0): Subtract the mean BGR pixel values of the training dataset. This centers the data, helping network performance at inference
4. Output: A 4D blob with shape (1, 3, 300, 300) — batch, channels, height, width

### 6.3 Bounding Box Coordinates
The network returns normalized coordinates in range [0, 1]. Multiplying by image dimensions converts to pixel coordinates:
```python
box = detections[0, 0, i, 3:7] * np.array([img_w, img_h, img_w, img_h])
# Values: [startX_norm, startY_norm, endX_norm, endY_norm]
```

---

## 7. What is a Neural Network?

A neural network is a mathematical model loosely inspired by biological neurons in the brain. It consists of layers of interconnected neurons (mathematical functions).

### 7.1 Basic Structure
```
Input Layer -> [Hidden Layer 1] -> [Hidden Layer 2] -> ... -> Output Layer
```

Each connection has a weight — a number that determines how strongly the signal from one neuron influences the next. Learning means finding the right weights.

### 7.2 Forward Pass
Data flows from input to output through each layer:
```
z = W · x + b          (W = weight matrix, x = input, b = bias)
a = activation(z)      (e.g., ReLU, Softmax)
```

### 7.3 Training (Backward Pass)
1. Make a prediction with current weights (forward pass)
2. Calculate the error (loss function: how wrong were we?)
3. Calculate how to adjust each weight to reduce the error (backpropagation + gradient descent)
4. Update weights: W = W - learning_rate x gradient
5. Repeat for every batch of training data, for multiple epochs

### 7.4 Loss Function
For binary classification (mask / no mask) we use binary crossentropy:
```
Loss = -[y * log(p) + (1-y) * log(1-p)]
```
Where y is the true label (0 or 1) and p is the predicted probability. This loss is 0 when perfect and grows with error.

### 7.5 Optimizer — Adam
We use the Adam optimizer (Adaptive Moment Estimation). It automatically adjusts the learning rate for each weight based on historical gradients. This makes training faster and more stable than basic Gradient Descent.
```python
optimizer = Adam(learning_rate=1e-4)   # learning rate = 0.0001
```

---

## 8. Convolutional Neural Networks (CNN)

CNNs are a special type of neural network designed for image data.

### 8.1 Convolutional Layer
A small sliding window (kernel or filter) moves across the entire image. At each position, it computes a dot product with the image pixels beneath it, producing one value in the output feature map.

**What does a kernel learn?**
- In early layers: edges (horizontal, vertical, diagonal), corners
- In middle layers: curves, textures, patterns
- In deep layers: complex shapes like eyes, noses, facial structures

Each convolutional layer has many kernels (e.g., 32, 64, 128), each detecting a different pattern.

### 8.2 Activation Function — ReLU
After each convolution, ReLU (Rectified Linear Unit) is applied:
```
ReLU(x) = max(0, x)
```
Any negative value becomes 0. Positive values pass through. This introduces non-linearity, allowing the network to learn complex patterns.

### 8.3 Pooling Layer
Max Pooling reduces spatial dimensions:
```
Take the maximum value in each 2x2 block -> halve the width and height
```
This makes the network tolerant to small translations and reduces computation.

### 8.4 Fully Connected Layer (Dense)
After conv+pool layers, the 3D feature maps are flattened into a 1D vector. Dense layers then combine all features to make the final classification.
```python
Dense(128, activation='relu')    # 128 neurons, each sees all previous features
Dense(2,   activation='softmax') # 2 output neurons (mask / no mask)
```

---

## 9. Transfer Learning

### 9.1 The Problem With Training From Scratch
A CNN needs tens of thousands or millions of images to learn good visual features from zero. We only have ~3,800 mask dataset images.

### 9.2 The Solution — Pre-trained Weights
MobileNetV2 was pre-trained by Google on ImageNet — 1.2 million images across 1000 categories. During this training, the network learned universal visual features: edges, textures, shapes, objects. These features are transferable to our task.

### 9.3 How We Apply Transfer Learning
```python
base_model = MobileNetV2(weights="imagenet", include_top=False,
                         input_tensor=Input(shape=(224, 224, 3)))
base_model.trainable = False   # FREEZE all pre-trained layers
```

We remove the top (the ImageNet classification head) and add our own:
```python
head = base_model.output
head = AveragePooling2D(pool_size=(7, 7))(head)  # reduce feature maps
head = Flatten()(head)                            # flatten to 1D vector
head = Dense(128, activation="relu")(head)        # mask-specific features
head = Dropout(0.5)(head)                         # prevent overfitting
head = Dense(2, activation="softmax")(head)       # binary output
```

Only the 5 custom head layers are trained. This is why training only takes 5 epochs on a CPU.

### 9.4 Benefits
- Trains much faster (5 epochs vs hundreds)
- Needs far less data
- Achieves higher accuracy than training from scratch
- Achieves greater than 99% accuracy on test set

---

## 10. MobileNetV2 Architecture

### 10.1 Standard Convolution vs Depthwise Separable Convolution
Standard convolution on an H x W x C input with K filters:
```
Computation = H x W x C x K x k x k     (k = kernel size)
```

Depthwise Separable Convolution splits this into two steps:

Step 1 — Depthwise Convolution (one filter per channel):
```
Computation = H x W x C x k x k
```

Step 2 — Pointwise Convolution (1x1 to combine channels):
```
Computation = H x W x C x K
```

For k=3, K=256: Standard = 2304 ops/pixel, Depthwise = 265 ops/pixel — approximately 8.7x faster with minimal accuracy loss.

### 10.2 Inverted Residuals
MobileNetV2 uses inverted residual blocks:
1. Expand channels (e.g., 32 -> 192) using 1x1 conv
2. Apply Depthwise conv at expanded size
3. Project back down (e.g., 192 -> 32) with linear 1x1 conv
4. Skip connection adds input to output

This makes it extraordinarily parameter-efficient and able to run real-time on a CPU.

---

## 11. Preprocessing Pipeline — The Critical Steps

Training and inference data MUST go through the IDENTICAL pipeline. Any mismatch causes catastrophic performance degradation.

### Step 1 — Crop the Face ROI
```python
face_roi = frame[y:y + h, x:x + w]
# Crops the rectangular face region from the full frame
```

### Step 2 — Resize to 224x224
```python
face_resized = cv2.resize(face_roi, (224, 224))
```
MobileNetV2's input layer is hard-coded to accept (224, 224, 3) tensors.

### Step 3 — Convert BGR to RGB
```python
face_rgb = cv2.cvtColor(face_resized, cv2.COLOR_BGR2RGB)
```
OpenCV stores pixels in BGR. The model was trained on RGB. If skipped, the model sees channels swapped.

### Step 4 — MobileNetV2 Normalization
```python
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
face_preprocessed = preprocess_input(face_rgb.astype("float32"))
# Scales pixel values: (pixel / 127.5) - 1.0
# Range changes from [0, 255] to [-1.0, 1.0]
```

### Step 5 — Add Batch Dimension
```python
face_input = np.expand_dims(face_preprocessed, axis=0)
# Shape: (224, 224, 3) -> (1, 224, 224, 3)
```

### Step 6 — Model Inference
```python
predictions = model.predict(face_input, verbose=0)
# predictions shape: (1, 2)  e.g., [[0.97, 0.03]]
class_idx  = np.argmax(predictions[0])              # 0 = with_mask
confidence = float(predictions[0][class_idx])       # 0.97
label      = CLASS_LABELS[class_idx]                # "with_mask"
```

---

## 12. The BGR Bug — What Went Wrong and How It Was Fixed

### 12.1 The Bug
The original code preprocessed faces like this:
```python
# WRONG CODE
face_resized    = cv2.resize(face_roi_bgr, (IMG_SIZE, IMG_SIZE))
face_normalized = face_resized.astype("float32") / 255.0   # wrong range
face_input      = np.expand_dims(face_normalized, axis=0)  # no BGR->RGB
```

Two errors:
1. BGR not converted to RGB — channels were in wrong order
2. Divided by 255 instead of using preprocess_input — range [0,1] not [-1,1]

### 12.2 Why This Caused Beards to Be Classified as "Mask"
The training code in `train_model.py` correctly did:
```python
img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)   # correct
img = preprocess_input(img)                   # correct
```

But inference used wrong preprocessing. The mismatch meant the model received alien-looking data at runtime. A dark textured blob covering the lower face (a beard) in the wrong color space and wrong value range created pixel patterns mathematically identical to what the model had learned to call "a dark surgical mask covering the face." So it output 100% confidence for "with_mask" on anyone with a beard or dark skin around the chin.

### 12.3 The Fix
```python
# CORRECT CODE
face_resized      = cv2.resize(face_roi_bgr, (IMG_SIZE, IMG_SIZE))
face_rgb          = cv2.cvtColor(face_resized, cv2.COLOR_BGR2RGB)  # Fix 1
face_preprocessed = preprocess_input(face_rgb.astype("float32"))   # Fix 2
face_input        = np.expand_dims(face_preprocessed, axis=0)
```

**The Lesson:** Training and inference preprocessing MUST be identical. Even a small mismatch like [0,1] vs [-1,1] can cause catastrophic failure.

---

## 13. Model Training — train_model.py Walkthrough

### 13.1 Dataset Download
Downloads a ~50MB ZIP from GitHub containing ~3,800 images in `with_mask/` and `without_mask/` folders.

### 13.2 Label Encoding
```python
lb     = LabelBinarizer()
labels = lb.fit_transform(labels)             # string -> 0 or 1 (alphabetical)
labels = to_categorical(labels, num_classes=2) # 0 -> [1,0], 1 -> [0,1]
```
- LabelBinarizer: converts string labels to integers (alphabetical: with_mask=0, without_mask=1)
- to_categorical: converts integers to one-hot vectors for softmax training

### 13.3 Train/Test Split
```python
X_train, X_test, y_train, y_test = train_test_split(
    data, labels, test_size=0.20, stratify=labels, random_state=42
)
```
- 80% training, 20% testing
- stratify=labels: ensures both splits have same proportion of mask/no-mask
- random_state=42: reproducible shuffle

### 13.4 Training
```python
H = model.fit(
    aug.flow(X_train, y_train, batch_size=32),
    steps_per_epoch=len(X_train) // 32,
    validation_data=(X_test, y_test),
    epochs=5
)
```
- epochs=5: passes through the entire training set 5 times
- batch_size=32: updates weights after every 32 images
- steps_per_epoch = len(X_train) / batch_size

---

## 14. Data Augmentation

During training, random transformations are applied on-the-fly using `ImageDataGenerator`:
```python
aug = ImageDataGenerator(
    rotation_range=20,       # randomly rotate +-20 degrees
    zoom_range=0.15,         # randomly zoom up to 15%
    width_shift_range=0.2,   # randomly shift left/right up to 20%
    height_shift_range=0.2,  # randomly shift up/down up to 20%
    shear_range=0.15,        # random shear transformation
    horizontal_flip=True,    # randomly mirror left-right
    fill_mode="nearest"      # fill new pixels with nearest neighbor
)
```

**Why it helps:** Without augmentation, training on 3,800 images risks overfitting — the model memorizes exact images. With augmentation, the model must recognize a mask even if the face is tilted, zoomed, or shifted — making it far more robust at inference time.

---

## 15. Softmax, ArgMax, and Confidence Scores

### 15.1 Softmax
The final Dense layer uses softmax activation. Given raw network outputs (logits), softmax converts them to a probability distribution:
```
softmax(zi) = e^zi / sum(e^zj for all j)
```

Properties:
- All output values are between 0 and 1
- All output values sum to exactly 1.0
- Larger logits get proportionally larger probabilities

Example:
```
Raw logits:  [2.3, -0.5]
Softmax:     [0.945, 0.055]  ->  94.5% mask, 5.5% no mask
```

### 15.2 ArgMax
```python
class_idx = np.argmax(predictions[0])
# Returns the INDEX of the highest value
# [0.945, 0.055] -> index 0 -> CLASS_LABELS[0] = "with_mask"
```

### 15.3 Confidence Score
```python
confidence = float(predictions[0][class_idx])
# The probability at the predicted class index, displayed as "Mask: 94.5%"
```

---

## 16. Dropout and Regularization

### 16.1 Overfitting
Overfitting happens when a model memorizes training data instead of learning generalizable patterns. Result: very high training accuracy but poor performance on new images.

### 16.2 Dropout
```python
Dropout(0.5)
```
During each training step, 50% of neurons in this layer are randomly set to zero. This forces the network to learn distributed, redundant representations.

Dropout is ONLY active during training. During inference, all neurons are active with their outputs scaled by the dropout probability.

### 16.3 Intuition
Think of it like training a sports team where random players are unavailable for each practice. The team cannot rely on any one player, so everyone develops their skills. The result is a more robust team.

---

## 17. Face Occlusion Detection — Full Walkthrough

### 17.1 The Core Challenge
Skin colour detection sounds simple. But in practice:
- Walls can be beige or pinkish
- Wooden furniture is warm brown
- The FACE ITSELF is the biggest skin blob in any image

If you detect skin everywhere in the frame, you get constant false positives. And if you exclude the face, you remove the very signal that matters (a hand overlapping the face).

### 17.2 The Solution — Proximity Halo (Periface Zone)
Key insight: A hand covering the face MUST approach from nearby. Walls are far away — they never touch the face. So we only look in the zone IMMEDIATELY AROUND the face.

```
Face detected at: (100, 80, 120, 150) = x, y, width, height
Face region: left=100, top=80, right=220, bottom=230

Halo zone (asymmetric):
  - left:   100 - (120 x 0.80) = 4     (80% of face width)
  - right:  220 + (120 x 0.80) = 316   (80% of face width)
  - top:    80  - (150 x 0.50) = 5     (50% of face height)
  - bottom: 230 + (150 x 0.15) = 252   (only 15% below chin)
```

Why asymmetric? Hands reach from sides and above. Below the chin is the neck — we must not get too close to it.

### 17.3 Face Exclusion Inside the Halo
After cropping the halo patch, the face region is zeroed out:
```python
patch[py1:py2, px1:px2] = 0   # set face pixels to black
```
Now the face skin cannot contribute to any skin contour.

### 17.4 YCrCb Skin Mask
```python
blurred = cv2.GaussianBlur(patch, (5, 5), 0)
ycrcb   = cv2.cvtColor(blurred, cv2.COLOR_BGR2YCrCb)
skin    = cv2.inRange(ycrcb, np.array([0, 128, 70]), np.array([255, 185, 135]))
```

### 17.5 Morphological Cleanup
```python
kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
skin = cv2.morphologyEx(skin, cv2.MORPH_OPEN,  kernel, iterations=1)
skin = cv2.morphologyEx(skin, cv2.MORPH_CLOSE, kernel, iterations=2)
```

### 17.6 The Six-Guard Filtering Pipeline
Each contour must pass all six guards to be declared a hand:

**Guard 0a — Minimum Area:**
```python
if area < max(400, int(face_area * 0.08)):
    continue  # too small — noise
```

**Guard 0b — Maximum Area:**
```python
if area > int(face_area * 1.8):
    continue  # too large — body part (neck, shoulder, torso)
```
Critical for eliminating the neck false positive.

**Guard 1 — Centroid-Y:**
```python
M = cv2.moments(cnt)
centroid_y = int(M["m01"] / M["m00"]) + oy   # in frame coordinates
if centroid_y > (fy + fh) * 1.10:
    continue  # center is below the chin -> neck/chest skin
```
cv2.moments() returns geometric moments. m01/m00 is the centroid Y coordinate.

**Guard 2 — Aspect Ratio:**
```python
aspect = cw / max(ch, 1)
if aspect > 4.0 or aspect < 0.18:
    continue  # extreme sliver — likely shadow or wall edge
```

**Guard 3 — Outside Fraction:**
```python
outside_frac = 1.0 - (intersection_area / hand_box_area)
if outside_frac < 0.25:
    continue  # mostly inside face -> face skin remnant
```

**Guard 4 — Face Overlap:**
```python
overlap_of_face = intersection_area / face_area
if overlap_of_face < 0.05:
    continue  # not actually touching the face
```

---

## 18. YCrCb Color Space — Why It Beats HSV

| Property | HSV | YCrCb |
|----------|-----|-------|
| Brightness channel | V (Value) | Y (Luma) |
| Color channels | H (Hue), S (Saturation) | Cr, Cb (chrominance differences) |
| Skin detection stability | Poor — skin hue shifts with lighting | Excellent — Cr/Cb independent of brightness |
| Wall false positives | High — warm walls match skin hue | Lower — walls rarely match Cr AND Cb together |
| Webcam suitability | Moderate | High |

**Why Cr and Cb are stable:**
- Cr = R - Y (red component relative to neutral gray)
- Cb = B - Y (blue component relative to neutral gray)

Because these are DIFFERENCES from luma, changing overall brightness affects Y proportionally but keeps Cr and Cb nearly constant. The relationship between red, blue, and overall brightness stays constant for a given skin tone regardless of lighting.

---

## 19. Morphological Operations

These classical image processing operations manipulate the shape/structure of binary masks.

### 19.1 Erosion
Slides a kernel across the binary image. A pixel remains white ONLY if ALL pixels under the kernel are white.
Effect: Shrinks white regions. Removes small isolated noise blobs.
```python
cv2.erode(mask, kernel, iterations=1)
```

### 19.2 Dilation
A pixel becomes white if AT LEAST ONE pixel under the kernel is white.
Effect: Grows white regions. Fills small holes. Connects nearby fragments.
```python
cv2.dilate(mask, kernel, iterations=2)
```

### 19.3 Opening (Erode then Dilate)
```python
cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
```
Net effect: Removes small noise without significantly changing large blobs.
Used for: Cleaning up random skin-colored pixels in the halo background.

### 19.4 Closing (Dilate then Erode)
```python
cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
```
Net effect: Fills small dark gaps inside white regions.
Used for: Making a hand contour solid — filling gaps from rings, knuckle shadows, skin variation across fingers.

### 19.5 Structural Element
```python
kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
```
An ellipse better matches organic skin shapes than a square. A 5x5 ellipse extends 5 pixels in each direction.

---

## 20. Contour Detection and Filtering

### 20.1 What is a Contour?
A contour is a curve joining all continuous points along a boundary where the image has the same colour or intensity. In a binary mask, contours are outlines of white regions.

```python
contours, hierarchy = cv2.findContours(binary_mask, mode, method)
```

Parameters:
- `cv2.RETR_EXTERNAL` — only retrieve outermost contours
- `cv2.CHAIN_APPROX_SIMPLE` — compress straight segments, store only corner points

### 20.2 Contour Area
```python
area = cv2.contourArea(cnt)
```
Number of pixels enclosed by the contour. Used for size-based filtering.

### 20.3 Bounding Rectangle
```python
x, y, w, h = cv2.boundingRect(cnt)
```
Returns the smallest upright rectangle containing the contour.

### 20.4 Moments and Centroid
```python
M  = cv2.moments(cnt)
cx = int(M["m10"] / M["m00"])  # centroid X
cy = int(M["m01"] / M["m00"])  # centroid Y
```
Moments are weighted sums of pixel positions. The centroid (center of mass) is m10/m00 for X and m01/m00 for Y.

---

## 21. Bounding Box Math and IoU

### 21.1 Bounding Box Representation
All bounding boxes use (x, y, w, h) format:
- x, y = top-left corner coordinates
- w, h = width and height
- x2 = x + w, y2 = y + h = bottom-right corner

### 21.2 Intersection Area
```python
ax1, ay1 = x_A, y_A
ax2, ay2 = x_A + w_A, y_A + h_A
bx1, by1 = x_B, y_B
bx2, by2 = x_B + w_B, y_B + h_B

inter_w    = max(0, min(ax2, bx2) - max(ax1, bx1))
inter_h    = max(0, min(ay2, by2) - max(ay1, by1))
inter_area = inter_w * inter_h
```

### 21.3 IoU (Intersection over Union)
```
IoU = Intersection Area / Union Area
Union Area = Area_A + Area_B - Intersection Area
```
- IoU = 0.0 means no overlap
- IoU = 1.0 means perfect overlap (identical boxes)
- IoU > 0.5 is generally considered a good match

In this project we use simpler overlap fractions:
- Face overlap fraction = intersection / face_area (how much of face is covered)
- Hand inside fraction = intersection / hand_area (how much of hand is inside face box)

---

## 22. The Alert System — Design and Threading

### 22.1 Why Threading for Sound?
`winsound.Beep()` is a blocking call — the program waits until the beep finishes. If called directly in the main loop, the webcam would freeze for 500ms every alert.

Solution: Run each beep in a separate daemon thread:
```python
threading.Thread(target=winsound.Beep, args=(1000, 500), daemon=True).start()
# daemon=True: thread dies automatically when main program exits
```

### 22.2 No Mask Alert Logic
```python
if no_mask_found:
    if no_mask_start_time is None:
        no_mask_start_time = current_time    # start timing
    else:
        lapsed = current_time - no_mask_start_time
        if elapsed >= 2.5:                   # 2.5 second sustained violation
            # DRAW red banner
            if current_time - last_alert_time > 5.0:   # 5 second cooldown
                play_alert_sound()                      # 1000 Hz, 500 ms
                save_output_image(...)                  # auto-save evidence
                last_alert_time = current_time
else:
    no_mask_start_time = None    # reset if compliant
```

Why a 2.5-second timer? Prevents false alerts from momentary occlusion (someone tilting their head).
Why a 5-second cooldown? Prevents the alarm from beeping 30 times per second during a sustained violation.

### 22.3 Occlusion Alert Logic
```python
if occlusion_found:
    # DRAW orange banner
    if current_time - last_occlusion_alert_time > 3.0:   # 3 second cooldown
        play_occlusion_alert()   # 1500 Hz double-beep
        save_output_image(...)   # prefix: "occlusion_"
        last_occlusion_alert_time = current_time
```
No sustained timer needed for occlusion — once a hand is detected, alert immediately.

### 22.4 How the Two Sounds Differ
```python
def play_alert_sound():        # NO MASK
    winsound.Beep(1000, 500)   # 1000 Hz for 500 ms (low, slow, single)

def play_occlusion_alert():    # HAND OCCLUSION
    winsound.Beep(1500, 200)   # 1500 Hz for 200 ms
    time.sleep(0.1)
    winsound.Beep(1500, 200)   # 1500 Hz for 200 ms (high, fast, double)
```

An operator can tell which violation occurred without looking at the screen:
- Low, long, single tone = No Mask
- High, rapid, double-tap = Hand Occlusion

---

## 23. The Main Detection Pipeline — Frame by Frame

Exact sequence every ~33ms (at 30 FPS):

```
1. cap.read()
   -> Grabs raw BGR frame from webcam: shape (480, 640, 3)

2. detect_faces(frame, face_net)
   -> blobFromImage -> (1, 3, 300, 300) blob
   -> face_net.forward() -> (1, 1, 200, 7) detections array
   -> Filter confidence > 0.5 -> list of (x, y, w, h) face boxes

3. For each face: detect_hand_occlusion(frame, face_box)
   -> Compute asymmetric halo zone (80%, 80%, 50%, 15%)
   -> Crop halo patch from frame
   -> Zero out face region in patch
   -> GaussianBlur -> YCrCb -> cv2.inRange -> binary skin mask
   -> MORPH_OPEN (remove noise) -> MORPH_CLOSE (fill gaps)
   -> findContours -> run 6 guards -> hand_boxes, occluded flag

4. For each face: preprocess_face(face_roi)
   -> cv2.resize to (224, 224)
   -> cv2.cvtColor BGR to RGB
   -> preprocess_input to [-1, 1] normalization
   -> np.expand_dims to (1, 224, 224, 3)

5. model.predict(face_input, verbose=0)
   -> [P_with_mask, P_without_mask] -> argmax -> label + confidence

6. draw_annotation(annotated_frame, ...)
   -> Bounding box + label text + confidence + [OCCLUDED] if needed

7. Alert Logic
   -> Mask: check 2.5s timer -> red banner -> beep 1000Hz -> save violation_*
   -> Occlude: check 3s cooldown -> orange banner -> double-beep 1500Hz -> save occlusion_*

8. HUD Overlay
   -> FPS | Faces | Violations | Occlusions (cyan text at top of frame)

9. cv2.imshow() -> user sees annotated frame

10. cv2.waitKey(1) -> check for ESC or S key press
```

---

## 24. Output Management and Evidence Saving

### 24.1 Directory Setup
```python
abs_output = os.path.abspath("output")
os.makedirs(abs_output, exist_ok=True)
```

### 24.2 Timestamped Filenames
```python
timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
filename  = f"{prefix}_{timestamp}.jpg"
# Examples:
# violation_20260408_143055.jpg
# occlusion_20260408_143122.jpg
# webcam_20260408_143200.jpg
```
Timestamps ensure no file is ever overwritten.

### 24.3 Save With High Quality
```python
cv2.imwrite(saved_path, frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
```
Quality 95 gives high visual fidelity while keeping file sizes manageable. The annotated frame (with bounding boxes and banners) is saved — not the raw camera input.

### 24.4 Manual Save (S Key)
```python
elif key == ord('s') or key == ord('S'):
    save_output_image(last_processed, output_dir, prefix="webcam")
    flash = np.ones(processed_frame.shape, dtype="uint8") * 255
    cv2.imshow("Webcam Mask Detection", flash)
    cv2.waitKey(50)
```
The white flash (all pixels = 255 for 50ms) gives visual confirmation that the capture happened, similar to a camera flash.

---

## 25. Performance — Why the System is Real-Time

### 25.1 FPS Calculation
```python
frame_count += 1
elapsed = time.time() - start_time
if elapsed >= 1.0:
    fps = frame_count / elapsed
    frame_count = 0
    start_time = time.time()
```

### 25.2 Why MobileNetV2 is Fast Enough for CPU
- Depthwise Separable Convolutions: 8-9x fewer operations than standard convolutions
- Small input size: 224x224 is tiny — low resolution face crop
- Frozen base model: No gradient computation during inference — just a forward pass
- Typical speed: 10-25 FPS depending on CPU and number of faces

### 25.3 Why Per-Face Halo Detection is Efficient
Instead of computing a skin mask over the entire 640x480 frame (307,200 pixels), we compute it only over small halo patches per face. A typical face at webcam distance is about 100x150 pixels, making the halo patches roughly 340x390 pixels — less than half the frame area. Distant walls and backgrounds are never processed at all.

### 25.4 Daemon Threads for Sound
Alert sounds run on daemon threads so they do not block the main frame processing loop. The 500ms beep plays in a background thread while the webcam continues grabbing and processing frames at full speed.

---

## Quick Reference: Key Numbers to Remember

| Parameter | Value | Why |
|-----------|-------|-----|
| Face detection confidence threshold | 0.5 (50%) | Balance between recall and false positives |
| Model input size | 224x224 | MobileNetV2 requirement |
| Pixel normalization range | -1.0 to 1.0 | MobileNetV2 preprocess_input |
| YCrCb skin Cr range | 128 to 185 | Human skin chrominance |
| YCrCb skin Cb range | 70 to 135 | Human skin chrominance |
| Halo expansion left and right | 80% of face width | Hand approach zone |
| Halo expansion top | 50% of face height | Hand approach zone |
| Halo expansion bottom | 15% of face height | Minimal — avoids neck |
| Min hand area | 8% of face area | Reject noise |
| Max hand area | 1.8x face area | Reject neck and torso |
| Centroid-Y max | 110% of face bottom | Neck rejection |
| Outside face fraction min | 25% | Reject face remnants |
| Face overlap min | 5% | Must touch face |
| No Mask alert delay | 2.5 seconds | Sustained violation needed |
| No Mask alert cooldown | 5 seconds | Prevent spam |
| Occlusion cooldown | 3 seconds | Prevent spam |
| No Mask sound | 1000 Hz, 500ms, single beep | Distinctive low tone |
| Occlusion sound | 1500 Hz, 200ms, double beep | Distinctive high urgent tone |
| JPEG save quality | 95 | High quality evidence |
| Training epochs | 5 | Sufficient with transfer learning |
| Training batch size | 32 | Standard for GPU and CPU |
| Training train/test split | 80/20 | Industry standard |

---

## 26. Dataset Origin & Licensing

### 26.1 Where did the dataset come from?
The dataset used to train the mask classification model is the **Face Mask Detection** open-source dataset by Chandrika Deb, hosted on GitHub.

### 26.2 Exact Details:
- **Repository Link:** [https://github.com/chandrikadeb7/Face-Mask-Detection](https://github.com/chandrikadeb7/Face-Mask-Detection)
- **Direct Zip Download:** `https://github.com/chandrikadeb7/Face-Mask-Detection/archive/refs/heads/master.zip`
- **Size:** ~3,800 total images.
- **Classes:** 
  - `with_mask`: 1,915 images
  - `without_mask`: 1,918 images
- **Licence:** MIT Licence (free for academic, personal, and commercial use).

### 26.3 How it was acquired in the code
Instead of making the user manually download and extract the dataset before running the project, the `train_model.py` script contains a built-in automated downloader:

```python
import urllib.request
DATASET_URL = "https://github.com/chandrikadeb7/Face-Mask-Detection/archive/refs/heads/master.zip"
urllib.request.urlretrieve(DATASET_URL, "face_mask_dataset.zip")
```

The script automatically downloads the ZIP, extracts it locally into a folder, and points the training generators to the extracted `with_mask` and `without_mask` subdirectories.

---

*End of Viva Notes — Good luck!*
