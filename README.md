# Deaf-Speaks: Bilingual Real-Time Sign Language Classification (ASL & ArSL)

**Deaf-Speaks** is a PyTorch deep learning project for bilingual fingerspelling recognition across **American Sign Language (ASL — 29 classes)** and **Arabic Sign Language (ArSL — 32 classes)**. It benchmarks **four models**—two custom 4-block 2D CNNs trained from scratch (`baseline_en`, `baseline_ar`) against two two-stage fine-tuned pretrained `EfficientNet-B0` models (`pretrained_en`, `pretrained_ar`)—evaluated with leak-free stratified 3-fold cross-validation, controlled ablations, Grad-CAM error analysis, and real-time OpenCV webcam inference.

---

## Project Structure

```text
Deaf-Speaks/
├── checkpoints/                  # Saved model weights (.pth) — ignored by Git
│   ├── baseline_en/
│   ├── baseline_ar/
│   ├── pretrained_en/
│   └── pretrained_ar/
├── data/
│   ├── raw/                      # Unzipped datasets — ignored by Git
│   │   ├── en/                   # Kaggle ASL Alphabet (29 classes, 87k images)
│   │   └── ar/                   # Kaggle ASLAD-190K ArSL (32 classes, 190k images)
│   └── splits/                   # Leak-free 3-fold CV & 15% holdout CSVs
│       ├── en/                   # train_folds.csv & test.csv (ASL)
│       └── ar/                   # train_folds.csv & test.csv (ArSL)
├── notebooks/                    # Colab / Kaggle GPU runner notebooks
├── results/                      # Confusion matrices, Grad-CAM overlays, and metric logs
│   ├── baseline_en/
│   ├── baseline_ar/
│   ├── pretrained_en/
│   └── pretrained_ar/
├── src/
│   ├── models/
│   │   ├── __init__.py           # Model registry/factory for the 4 model names
│   │   ├── baseline_en.py        # 4-block 2D CNN (29 ASL classes)
│   │   ├── baseline_ar.py        # 4-block 2D CNN (32 ArSL classes)
│   │   ├── pretrained_en.py      # Pretrained EfficientNet-B0 (29 ASL classes)
│   │   └── pretrained_ar.py      # Pretrained EfficientNet-B0 (32 ArSL classes)
│   ├── split_data.py             # Generates stratified 3-fold + 15% test splits (--lang en/ar)
│   ├── dataset.py                # PyTorch Dataset, DataLoader, and transforms
│   ├── train.py                  # Shared Adam training & validation loop (--model <name>)
│   ├── evaluate.py               # Macro-F1, Precision/Recall, confusion matrix, & Grad-CAM
│   └── inference.py              # Real-time OpenCV webcam inference with language/model toggle
├── config.py                     # Central paths, class counts (EN: 29, AR: 32), & seed_everything()
├── requirements.txt              # Python dependencies
└── README.md
```

---

## Setup & Installation

### 1. Clone the Repository
```bash
git clone [https://github.com/YOUR_USERNAME/Deaf-Speaks.git](https://github.com/YOUR_USERNAME/Deaf-Speaks.git)
cd Deaf-Speaks
```

### 2. Install Requirements
```bash
pip install -r requirements.txt
```

*(Optional — NVIDIA GPU users)* Install PyTorch with CUDA support:
```bash
pip install torch torchvision --index-url [https://download.pytorch.org/whl/cu124](https://download.pytorch.org/whl/cu124)
```

---

## Datasets & Leak-Free Splits

We train and evaluate independently on two sign language alphabet datasets:

1. **English (ASL Alphabet):** 87,000 RGB images (200×200) across **29 classes** (`A–Z`, `space`, `del`, `nothing`). Because the original Kaggle test folder contains only 29 images, we build our own stratified holdout test set and supplement it with real-world webcam captures to measure domain shift.
   * Download from [Kaggle: ASL Alphabet](https://www.kaggle.com/datasets/grassknoted/asl-alphabet) and extract the 29 class folders into `data/raw/en/`.
2. **Arabic (ASLAD-190K):** 190,000 RGB images across **32 Arabic Sign Language (ArSL) classes**, captured with varied lighting, zoom, rotations, and backgrounds.
   * Download from [Kaggle: ASLAD-190K](https://www.kaggle.com/datasets/boulesnane/aslad-190k-arabic-sign-language-alphabet-dataset) and extract the 32 class folders into `data/raw/ar/`.

### Generate Reproducible Splits (`SEED = 42`)
```bash
python src/split_data.py --lang en
python src/split_data.py --lang ar
```

For each language (`en` and `ar`), this outputs:
* `data/splits/<lang>/test.csv` — **15% untouched holdout test set** (stratified across all classes).
* `data/splits/<lang>/train_folds.csv` — Remaining **85% split into 3 stratified folds** (`fold` 0, 1, 2) for 3-fold cross-validation.

---

## Models & Training

All experiments lock random seeds via `seed_everything(42)` in `config.py` and use the **Adam** optimizer.

| Model Name | Language | Classes | Architecture | Trainable Params |
| :--- | :---: | :---: | :--- | :---: |
| `baseline_en` | English (ASL) | 29 | Custom 4-Block 2D CNN + BatchNorm + GAP | 396,349 |
| `baseline_ar` | Arabic (ArSL) | 32 | Custom 4-Block 2D CNN + BatchNorm + GAP | 397,120 |
| `pretrained_en` | English (ASL) | 29 | Pretrained `EfficientNet-B0` (2-stage fine-tune) | ~4.0M |
| `pretrained_ar` | Arabic (ArSL) | 32 | Pretrained `EfficientNet-B0` (2-stage fine-tune) | ~4.0M |

### Architecture Notes
* **Baseline Models (`baseline_en`, `baseline_ar`):** 4 convolutional blocks (`3 → 32 → 64 → 128 → 256`, each `Conv2d + BatchNorm2d + ReLU + MaxPool2d`) → Global Average Pooling (`AdaptiveAvgPool2d((1, 1))`) → configurable `Dropout` → `Linear(256, num_classes)`.
* **Pretrained Models (`pretrained_en`, `pretrained_ar`):** Two-stage transfer learning on `EfficientNet-B0` — **Stage 1** freezes the backbone and trains the classifier head (`lr = 1e-3`); **Stage 2** unfreezes the backbone and fine-tunes end-to-end (`lr = 1e-4`).

### Training Commands
Train any of the four models on a specific fold (weights are saved to `checkpoints/<model>/`):
```bash
# English (ASL)
python src/train.py --model baseline_en --fold 0
python src/train.py --model pretrained_en --fold 0

# Arabic (ArSL)
python src/train.py --model baseline_ar --fold 0
python src/train.py --model pretrained_ar --fold 0
```

---

## Evaluation, Grad-CAM & Real-Time Inference

### Evaluate Checkpoints & Generate Grad-CAM
Computes **Macro-F1**, **Precision/Recall**, **Confusion Matrix**, misclassified image grids, and **Grad-CAM** heatmaps, saving outputs to `results/<model>/`:
```bash
python src/evaluate.py --model baseline_en --checkpoint checkpoints/baseline_en/best_fold0.pth
python src/evaluate.py --model pretrained_en --checkpoint checkpoints/pretrained_en/best_fold0.pth
python src/evaluate.py --model baseline_ar --checkpoint checkpoints/baseline_ar/best_fold0.pth
python src/evaluate.py --model pretrained_ar --checkpoint checkpoints/pretrained_ar/best_fold0.pth
```

### Run Real-Time Webcam Inference
Runs live OpenCV webcam capture with `collections.deque` prediction smoothing and model/language selection:
```bash
python src/inference.py --model pretrained_en --checkpoint checkpoints/pretrained_en/best_fold0.pth
```

---

## Experiment Results *(Update after final runs)*

### Model Comparison (Holdout Test Set & Real-World Webcam Set)
| Model | Language | Val Macro-F1 (3-Fold Mean ± Std) | Holdout Test Macro-F1 | Real-World Webcam Macro-F1 |
| :--- | :---: | :---: | :---: | :---: |
| `baseline_en` | ASL (29) | TBD | TBD | TBD |
| `pretrained_en` | ASL (29) | TBD | TBD | TBD |
| `baseline_ar` | ArSL (32) | TBD | TBD | TBD |
| `pretrained_ar` | ArSL (32) | TBD | TBD | TBD |

### Ablation Study Summary
| Experiment | Variant | Model(s) | Val Macro-F1 | Notes |
| :--- | :--- | :--- | :---: | :--- |
| Baseline Regularization | Dropout `0.0` vs. `0.4` + Weight Decay | `baseline_en`, `baseline_ar` | TBD | |
| Baseline Learning Rate | `1e-3` vs. `3e-4` | `baseline_en`, `baseline_ar` | TBD | |
| Pretrained Freezing | Frozen Backbone (Linear Probe) vs. Full Fine-Tune | `pretrained_en`, `pretrained_ar` | TBD | |
| Data Augmentation | Off vs. Rotation + ColorJitter + RandomResizedCrop | All 4 models | TBD | |

---

## Limitations

* **Static gestures only:** Signs requiring motion (such as `J` and `Z` in ASL) cannot be fully represented by a single static frame.
* **Domain shift:** Models trained on uniform backgrounds (especially ASL Alphabet) can degrade under cluttered real-world backgrounds or unseen lighting without strong data augmentation or hand cropping.
* **Visually similar classes:** Static hand shapes with subtle finger-placement differences (e.g., `M`, `N`, `S`, `T` in ASL, and closely related hand postures in ArSL) account for most misclassifications.

---

## Acknowledgements & Citations

* **ASL Alphabet Dataset:** Nagaraj, Akash (2018). *ASL Alphabet*. Kaggle. DOI: `10.34740/KAGGLE/DSV/29550`.
* **ASLAD-190K Dataset:** Boulesnane, A., Bellil, L. & Ghiri, M.G. (2025). *A hybrid CNN-random forest model with landmark angles for real-time Arabic sign language recognition*. Neural Computing and Applications, 37, 2641–2662. DOI: `10.1007/s00521-024-10729-7` (Dataset DOI: `10.17632/2fgpn5dwgc.2`).
