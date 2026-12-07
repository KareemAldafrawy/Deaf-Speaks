# Deaf-Speaks: Bilingual Real-Time Sign Language Classification (ASL & ArSL)

**Deaf-Speaks** is a PyTorch deep learning project for bilingual fingerspelling recognition across **American Sign Language (ASL — 29 classes)** and **Arabic Sign Language (ArSL — 32 classes)**. It benchmarks **four models**—two custom 4-block 2D CNNs trained from scratch (`baseline_en`, `baseline_ar`) against two two-stage fine-tuned pretrained `EfficientNet-B0` models (`pretrained_en`, `pretrained_ar`)—evaluated with leak-free stratified splits, controlled ablations, Grad-CAM error analysis, ONNX export, and real-time OpenCV webcam inference.

---

## Project Structure

```text
Deaf-Speaks/
├── data/
│   └── splits/                   # Leak-free stratified 70/15/15 CSVs (train, val, test)
│       ├── en/                   # ASL splits (train.csv, val.csv, test.csv)
│       └── ar/                   # ArSL splits (train.csv, val.csv, test.csv)
├── exports/                      # Exported ONNX models (.onnx) — ignored by Git
├── models/
│   ├── __init__.py               # Model registry/factory for the 4 model names
│   ├── baseline_en.py            # Custom 4-block 2D CNN (29 ASL classes)
│   ├── baseline_ar.py            # Custom 4-block 2D CNN (32 ArSL classes)
│   ├── pretrained_en.py          # Pretrained EfficientNet-B0 (29 ASL classes)
│   └── pretrained_ar.py          # Pretrained EfficientNet-B0 (32 ArSL classes)
├── raw_data/                     # Unzipped datasets — ignored by Git
│   ├── en/                       # Kaggle ASL Alphabet (29 classes, 87k images)
│   └── ar/                       # Kaggle ASLAD-190K ArSL (32 classes, 190k images)
├── results/                      # Confusion matrices, Grad-CAM overlays, and metric logs
│   ├── baseline_en/
│   ├── baseline_ar/
│   ├── pretrained_en/
│   └── pretrained_ar/
├── utils/
│   ├── __init__.py
│   ├── config.py                 # Central paths, class counts (EN: 29, AR: 32), & seed_everything()
│   └── dataset.py                # PyTorch Dataset, DataLoader, and transforms
├── weights/                      # Saved model weights (.pth) — ignored by Git
│   ├── baseline_en/
│   ├── baseline_ar/
│   ├── pretrained_en/
│   └── pretrained_ar/
├── .gitignore
├── compare_models.py             # Side-by-side benchmarking across all 4 models
├── evaluate.py                   # Macro-F1, Precision/Recall, confusion matrix, & Grad-CAM
├── export_onnx.py                # Exports trained .pth checkpoints to ONNX for fast inference
├── inspect_dataset.py            # Dataset inspection & EDA (class counts, image stats)
├── prepare_data.py               # Stratified 70/15/15 train/val/test split generator (--lang en/ar)
├── README.md
├── requirements.txt              # Python dependencies
├── test_webcam.py                # Real-time OpenCV webcam inference with prediction smoothing
└── train.py                      # Shared Adam training & validation loop (--model <name>)
```

---

## Setup & Installation

### 1. Clone the Repository
```bash
git clone [https://github.com/YOUR_USERNAME/Deaf-Speaks.git](https://github.com/YOUR_USERNAME/Deaf-Speaks.git)
cd Deaf-Speaks
```

### 2. Create a Virtual Environment & Install Dependencies
```bash
python -m venv .venv

# Windows (PowerShell):
.venv\Scripts\Activate.ps1

# macOS / Linux:
source .venv/bin/activate

pip install -r requirements.txt
```

*(Optional — NVIDIA GPU users)* Install PyTorch with CUDA support:
```bash
pip install torch torchvision --index-url [https://download.pytorch.org/whl/cu124](https://download.pytorch.org/whl/cu124)
```

---

## Datasets & Data Preparation

We train and evaluate independently on two sign language alphabet datasets:

1. **English (ASL Alphabet):** 87,000 RGB images (200×200) across **29 classes** (`A–Z`, `space`, `del`, `nothing`). Because the original Kaggle test folder contains only 29 images, we construct our own stratified holdout test set and supplement it with real-world webcam captures to measure domain shift.
   * Download from [Kaggle: ASL Alphabet](https://www.kaggle.com/datasets/grassknoted/asl-alphabet) and extract the 29 class folders into `raw_data/en/`.
2. **Arabic (ASLAD-190K):** 190,000 RGB images across **32 Arabic Sign Language (ArSL) classes**, captured under varied lighting, zoom, rotations, and backgrounds.
   * Download from [Kaggle: ASLAD-190K](https://www.kaggle.com/datasets/boulesnane/aslad-190k-arabic-sign-language-alphabet-dataset) and extract the 32 class folders into `raw_data/ar/`.

*(Check `DATA_DIRS` in `utils/config.py` if your unzipped dataset has nested wrapper folders.)*

### 1. Inspect the Datasets (EDA)
```bash
python inspect_dataset.py
```

### 2. Generate Reproducible Stratified Splits (`SEED = 42`)
```bash
# Split both languages at once
python prepare_data.py

# Or split individually
python prepare_data.py --lang en
python prepare_data.py --lang ar
```

For each language (`en` and `ar`), this outputs leak-free stratified splits into `data/splits/<lang>/`:
* `train.csv` — **70%** training set
* `val.csv` — **15%** validation set
* `test.csv` — **15%** untouched holdout test set

---

## Models & Training

All experiments lock random seeds via `seed_everything(42)` in `utils/config.py` and use the **Adam** optimizer.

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
Train any of the four models (checkpoints are saved to `weights/<model>/`):
```bash
# English (ASL)
python train.py --model baseline_en
python train.py --model pretrained_en

# Arabic (ArSL)
python train.py --model baseline_ar
python train.py --model pretrained_ar
```

---

## Evaluation, Comparison, ONNX Export & Webcam Inference

### 1. Evaluate a Model & Generate Grad-CAM
Computes **Macro-F1**, **Precision/Recall**, **Confusion Matrix**, misclassified image grids, and **Grad-CAM** overlays, saving outputs to `results/<model>/`:
```bash
python evaluate.py --model baseline_en --checkpoint weights/baseline_en/best.pth
python evaluate.py --model pretrained_en --checkpoint weights/pretrained_en/best.pth
python evaluate.py --model baseline_ar --checkpoint weights/baseline_ar/best.pth
python evaluate.py --model pretrained_ar --checkpoint weights/pretrained_ar/best.pth
```

### 2. Compare All Models
Generates side-by-side accuracy, Macro-F1, parameter count, and latency comparisons across your trained models:
```bash
python compare_models.py
```

### 3. Export to ONNX (Fast Inference)
Converts trained PyTorch `.pth` checkpoints into `.onnx` files saved in `exports/`:
```bash
python export_onnx.py --model pretrained_en --checkpoint weights/pretrained_en/best.pth
```

### 4. Run Real-Time Webcam Inference
Runs live OpenCV webcam capture with hand ROI cropping and `collections.deque` prediction smoothing:
```bash
python test_webcam.py --model pretrained_en --checkpoint weights/pretrained_en/best.pth
```

---

## Experiment Results *(Update after final runs)*

### Model Comparison (Holdout Test Set & Real-World Webcam Set)
| Model | Language | Val Macro-F1 | Holdout Test Macro-F1 | Real-World Webcam Macro-F1 |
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
