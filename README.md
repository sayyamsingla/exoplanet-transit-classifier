# Exoplanet Transit Classifier

A deep learning pipeline built in PyTorch to detect exoplanets from NASA Kepler mission data. The model classifies stellar light curves as either a **confirmed planet candidate** or a **false positive**, achieving **97.7% AUROC** and **93.9% recall** on a held-out test set.

---

## What is an Exoplanet?

An exoplanet is a planet that orbits a star outside our solar system. As of today, NASA has confirmed thousands of exoplanets — but finding them is extraordinarily difficult. They are too small and too far away to photograph directly. Instead, astronomers rely on indirect detection methods, the most powerful of which is the **transit method**.

---

## How Do We Detect Exoplanets?

When a planet passes in front of its host star relative to our line of sight, it blocks a tiny fraction of the star's light. This causes a brief, periodic dimming in the star's brightness — called a **transit event**. NASA's Kepler Space Telescope continuously monitored over 150,000 stars for exactly these dips in brightness.

The record of a star's brightness over time is called a **light curve**. A real planetary transit produces a characteristic U-shaped dip in the light curve — symmetric, with a flat bottom and sharp ingress and egress edges. However, many other astrophysical phenomena can mimic this shape, producing **false positives** that must be distinguished from genuine planets.

---

## The Classification Problem

Each Kepler light curve is labeled by NASA as one of:

- **PC (Planet Candidate)** → labeled `1` in this project
- **AFP (Astrophysical False Positive)** → labeled `0`
- **NTP (Non-Transiting Phenomenon)** → labeled `0`

This is an **imbalanced binary classification problem** — confirmed planet candidates are significantly rarer than false positives in the dataset.

---

## Architecture

The model is a **Y-shaped multimodal 1D CNN** — a dual-branch late-fusion architecture that processes two different views of each transit event independently before fusing them for classification.

Each Kepler TCE (Threshold Crossing Event) is represented by two light curve views:

- **Global View** — 2001 data points spanning the full orbital period, capturing long-range periodic structure
- **Local View** — 201 data points zoomed into the transit event itself, capturing fine-grained morphology like ingress sharpness and transit depth

```
Global View [1, 2001] ──► Conv1d + ReLU + MaxPool1d ──► Flatten ──►
                                                                      Cat ──► Dropout ──► Linear(512) ──► ReLU ──► Dropout ──► Linear(2)
Local View  [1, 201]  ──► Conv1d + ReLU + MaxPool1d ──► Flatten ──►
```

### Why Two Branches?

Forcing both views through shared convolutional filters would require those filters to serve two different frequency regimes simultaneously. Separate branches allow each set of filters to specialize — global branch filters develop sensitivity to long-period orbital structure, while local branch filters specialize in transit morphology.

---

## Training Details

| Hyperparameter | Value |
|---|---|
| Optimizer | Adam |
| Learning Rate | 0.0001 |
| Epochs | 20 |
| Batch Size | 32 |
| Dropout | 0.5 |
| Hidden Layer Size | 512 |
| Loss Function | CrossEntropyLoss (class-weighted) |

### Cost-Sensitive Learning

The dataset is imbalanced and the cost of errors is asymmetric — missing a real planet is far more consequential than a false alarm. Class weights were applied to the loss function to penalize missed planet detections more heavily:

```python
weight_false_positive = total / (2 * n_false_positives)
weight_planet         = total / (2 * n_planets)
```

This improved recall by **12 percentage points** on the test set.

---

## Results

### Test Set Performance

| Metric | Score |
|---|---|
| AUROC | 97.7% |
| Recall | 93.9% |
| Precision | 77.4% |
| Accuracy | 92.3% |

### Training and Validation Loss Curves

![Loss Curves](images/loss_curves.png)

### Confusion Matrix

![Confusion Matrix](images/confusion_matrix.png)

```
                 Predicted FP    Predicted Planet
Actual FP            1017             197
Actual Planet          18             342
```

The model missed only **18 real planets** out of 360 in the test set — catching 93.9% of all confirmed planet candidates.

---

## Dataset

Data sourced from the [NASA Kepler AstroNet dataset](https://github.com/google-research/exoplanet-ml), originally published by Shallue & Vanderburg (2018). Raw data is provided as TFRecord files parsed directly into PyTorch tensors using a custom `ExoplanetDataset` class.

---

## Requirements

```
torch
torchmetrics
tensorflow
numpy
matplotlib
seaborn
scikit-learn
```

Install with:

```bash
pip install -r requirements.txt
```

---

## Project Structure

```
exoplanet-transit-classifier/
│
├── README.md
├── requirements.txt
├── exoplanet_classifier.ipynb
└── images/
    ├── loss_curves.png
    └── confusion_matrix.png
```

---

## Key Concepts Demonstrated

- Multimodal late-fusion neural network architecture
- 1D convolutional feature extraction on time-series data
- Mini-batch gradient descent with PyTorch DataLoaders
- Validation-driven hyperparameter tuning
- Cost-sensitive learning for imbalanced classification
- Streaming evaluation metrics with torchmetrics
- End-to-end pipeline from raw NASA TFRecords to trained model
