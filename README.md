# Intelligent Plant Disease Detection & Explainable Vision Analytics System

A deep learning pipeline for automated plant disease classification from leaf images, combining CNN feature extraction, Bidirectional GRU temporal modeling, and attention mechanisms with Grad-CAM explainability.

---

## Architecture

```
Input Image (256×256 RGB)
        │
        ▼
┌───────────────────┐
│  Preprocessing    │  Resize · Normalize · Augment
└───────┬───────────┘
        │
        ▼
┌───────────────────┐
│   CNN Backbone    │  Conv2D → BN → ReLU → MaxPool (×4)
└───────┬───────────┘
        │
        ▼
┌───────────────────┐
│  Feature Reshape  │  Spatial → Sequential
└───────┬───────────┘
        │
        ▼
┌───────────────────┐
│    BiGRU Layer    │  Bidirectional context modeling
└───────┬───────────┘
        │
        ▼
┌───────────────────┐
│ Attention Module  │  Soft attention over time steps
└───────┬───────────┘
        │
        ▼
┌───────────────────┐
│  Dense Classifier │  FC → Dropout → Softmax (4 classes)
└───────┬───────────┘
        │
        ▼
  Disease Prediction + Grad-CAM Heatmap
```

---

## Results

| Metric              | Value  |
|---------------------|--------|
| Classification Accuracy | 96.4% |
| AUC-ROC Score       | 0.981  |
| Disease Classes     | 4      |
| Input Resolution    | 256×256 |

---

## Disease Classes

- Healthy
- Early Blight
- Late Blight
- Bacterial Spot

---

## Project Structure

```
plant-disease-detection/
│
├── data/
│   ├── raw/                    # Original leaf images per class
│   └── processed/              # Augmented and normalized images
│
├── models/
│   ├── cnn_bigru_attention.py  # Model architecture
│   └── saved/                  # Trained model weights (.h5)
│
├── src/
│   ├── preprocessing.py        # Image loading, augmentation, normalization
│   ├── train.py                # Training loop, callbacks, evaluation
│   ├── evaluate.py             # Metrics: accuracy, AUC-ROC, confusion matrix
│   └── gradcam.py              # Grad-CAM heatmap generation
│
├── notebooks/
│   ├── 01_data_exploration.ipynb
│   ├── 02_model_training.ipynb
│   └── 03_explainability.ipynb
│
├── outputs/
│   ├── plots/                  # Training curves, confusion matrix
│   └── heatmaps/               # Grad-CAM visualizations
│
├── requirements.txt
└── README.md
```

---

## Setup

```bash
git clone https://github.com/your-username/plant-disease-detection.git
cd plant-disease-detection
pip install -r requirements.txt
```

**requirements.txt**
```
tensorflow>=2.10.0
opencv-python>=4.7.0
numpy>=1.23.0
pandas>=1.5.0
scikit-learn>=1.2.0
matplotlib>=3.6.0
seaborn>=0.12.0
```

---

## Data Preparation

Expected directory structure:

```
data/raw/
├── healthy/
├── early_blight/
├── late_blight/
└── bacterial_spot/
```

Run preprocessing:

```bash
python src/preprocessing.py --input data/raw --output data/processed --img_size 256
```

Augmentation applied:
- Horizontal and vertical flips
- Random rotation (±20°)
- Brightness and contrast jitter
- Zoom range ±15%
- Per-channel normalization to [0, 1]

---

## Training

```bash
python src/train.py \
  --data_dir data/processed \
  --epochs 50 \
  --batch_size 32 \
  --learning_rate 0.001 \
  --model_save models/saved/best_model.h5
```

Training configuration:
- Optimizer: Adam (lr=0.001, decay on plateau)
- Loss: Categorical Crossentropy
- Callbacks: EarlyStopping (patience=10), ModelCheckpoint, ReduceLROnPlateau
- Train / Val / Test split: 70 / 15 / 15

---

## Evaluation

```bash
python src/evaluate.py --model models/saved/best_model.h5 --data_dir data/processed/test
```

Outputs:
- Accuracy and per-class precision / recall / F1
- AUC-ROC curve (one-vs-rest, macro average)
- Confusion matrix heatmap saved to `outputs/plots/`

---

## Grad-CAM Explainability

```bash
python src/gradcam.py \
  --model models/saved/best_model.h5 \
  --image path/to/leaf.jpg \
  --layer conv2d_3 \
  --output outputs/heatmaps/
```

Grad-CAM overlays highlight the exact leaf regions that drove each prediction, making model decisions interpretable and verifiable against agronomic domain knowledge.

---

## Model Architecture Detail

```python
import tensorflow as tf
from tensorflow.keras import layers, Model

def build_model(input_shape=(256, 256, 3), num_classes=4):

    inputs = layers.Input(shape=input_shape)

    x = layers.Conv2D(32, 3, padding='same', activation='relu')(inputs)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling2D()(x)

    x = layers.Conv2D(64, 3, padding='same', activation='relu')(x)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling2D()(x)

    x = layers.Conv2D(128, 3, padding='same', activation='relu')(x)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling2D()(x)

    x = layers.Conv2D(256, 3, padding='same', activation='relu')(x)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling2D()(x)

    h, w, c = x.shape[1], x.shape[2], x.shape[3]
    x = layers.Reshape((h * w, c))(x)

    x = layers.Bidirectional(layers.GRU(128, return_sequences=True))(x)

    attention = layers.Dense(1, activation='tanh')(x)
    attention = layers.Flatten()(attention)
    attention = layers.Activation('softmax')(attention)
    attention = layers.RepeatVector(256)(attention)
    attention = layers.Permute([2, 1])(attention)
    x = layers.Multiply()([x, attention])
    x = layers.Lambda(lambda t: tf.reduce_sum(t, axis=1))(x)

    x = layers.Dense(256, activation='relu')(x)
    x = layers.Dropout(0.5)(x)
    outputs = layers.Dense(num_classes, activation='softmax')(x)

    return Model(inputs, outputs)
```

---

## Grad-CAM Implementation

```python
import numpy as np
import cv2
import tensorflow as tf

def generate_gradcam(model, img_array, layer_name, class_idx):
    grad_model = tf.keras.Model(
        inputs=model.inputs,
        outputs=[model.get_layer(layer_name).output, model.output]
    )
    with tf.GradientTape() as tape:
        conv_outputs, predictions = grad_model(img_array)
        loss = predictions[:, class_idx]

    grads = tape.gradient(loss, conv_outputs)
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
    conv_outputs = conv_outputs[0]
    heatmap = conv_outputs @ pooled_grads[..., tf.newaxis]
    heatmap = tf.squeeze(heatmap)
    heatmap = tf.maximum(heatmap, 0) / (tf.math.reduce_max(heatmap) + 1e-8)
    return heatmap.numpy()

def overlay_heatmap(heatmap, original_img, alpha=0.4):
    heatmap_resized = cv2.resize(heatmap, (original_img.shape[1], original_img.shape[0]))
    heatmap_colored = cv2.applyColorMap(np.uint8(255 * heatmap_resized), cv2.COLORMAP_JET)
    heatmap_colored = cv2.cvtColor(heatmap_colored, cv2.COLOR_BGR2RGB)
    superimposed = cv2.addWeighted(original_img, 1 - alpha, heatmap_colored, alpha, 0)
    return superimposed
```

---

## Key Technical Contributions

- Combined CNN spatial features with BiGRU sequential modeling for richer leaf texture and pattern encoding
- Soft attention over GRU hidden states focuses classification on the most discriminative feature regions
- Grad-CAM applied to the final convolutional layer produces class-discriminative heatmaps without architectural modification
- Augmentation pipeline simulates real-world lighting variance and image quality degradation to improve field generalization

---

## Live Demo

[View deployed application](https://project5portfolio.netlify.app/)

---

## Tech Stack

`Python` `TensorFlow` `OpenCV` `NumPy` `Pandas` `scikit-learn` `Matplotlib`
