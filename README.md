# Acne Detection & Cross-Domain Classification

Object detection of acne lesions on ACNE04 (Part 1) and binary acne/non-acne classification with domain adaptation to DermNet (Part 2).

---

## Setup

```bash
git clone https://github.com/kaushikmadapati7/Acne-Detection.git
cd Acne-Detection
pip install -r requirements.txt
```

---

## Project Structure

```
.
├── data/
│   ├── data_prep.ipynb          # Run this first — builds all datasets
│   ├── acne04/
│   ├── dataset_cls_v2/          # Patch classification dataset
│   └── dermnet_cls/             # DermNet binary split
|   └── dermnet/                 # Official DermNet dataset
│
├── part1/
│   ├── part1_yolo.ipynb
│   ├── part1_rfdetr.ipynb
│   ├── part1_faster-r-cnn.ipynb
│   └── outputs/
│       ├── yolo_runs/
│       └── rfdetr_runs/
│
└── part2/
    ├── part2_classification.ipynb
    └── part2_domain-adaptation.ipynb
```

---

## Step 0: Data Preparation

> **Run this before anything else.**

Open and run **`data/data_prep.ipynb`**. It will:

1. Download ACNE04 from Roboflow in YOLO and COCO-JSON formats (requires a Roboflow API Key).
2. Download the original DermNet dataset from Kaggle and a binary acne/non-acne split derived from it.
3. Build `dataset_cls_v2` — patch-level binary classification crops from ACNE04.
4. Build `dermnet_cls` — DermNet images reorganized into `acne/` and `no_acne/` folders.
5. Write all relevant datasets to specified Google Drive Directory

Expect several minutes and several GB of disk space.

---

## Part 1: Acne Detection

**YOLOv8** — Run `part1/part1_yolo.ipynb`. Trains on ACNE04, reports mAP@50, mAP@50:95, pecision, and recall; saves sample detection images to `part1/outputs/yolo_runs/`.

**RF-DETR** — Run `part1/part1_rfdetr.ipynb`. Transformer-based detector using deformable attention (ICLR 2026). Same metrics and outputs, saved to `part1/outputs/rfdetr_runs/`.

**Faster R-CNN** *(incomplete)* — `part1/part1_faster-r-cnn.ipynb` contains a full ResNet-50-FPN implementation but training was cut short due to GPU memory constraints. Included for completeness.

---

## Part 2: Classification & Domain Adaptation

**Classification** — Run `part2/part2_classification.ipynb`. Trains three models on ACNE04 patches and evaluates on DermNet: Logistic Regression, a custom CNN, and ResNet with a linear head. Reports Accuracy, F1, and AUROC with ROC curves inline.

**Domain Adaptation** — Run `part2/part2_domain-adaptation.ipynb`. Applies adaptation strategies to reduce the ACNE04 → DermNet distribution gap:

- *Fully applied:* basic augmentation, ImageNet normalization, CORAL, DANN
- *Implemented but not run at full scale:* histogram matching, FDA, AdaIN, StyleContent Transform

Outputs a results table (Accuracy, F1, AUROC) and Grad-CAM maps for 10+ DermNet test images.

---

## Outputs

| Location | Contents |
|----------|----------|
| `part1/outputs/yolo_runs/` | Weights, metrics CSV, sample detections |
| `part1/outputs/rfdetr_runs/` | Weights, metrics CSV, sample detections |
| `part2/part2_classification.ipynb` | ROC curves, per-model metrics (inline) |
| `part2/part2_domain-adaptation.ipynb` | Adaptation results table, Grad-CAM figures (inline) |