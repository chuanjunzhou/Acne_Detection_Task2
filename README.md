# Part 2: Cross-Domain Acne Classification

## Overview

This project studies **cross-domain acne classification** using:

- **Source domain:** ACNE04 acne / non-acne patches constructed from lesion bounding boxes
- **Target domain:** DermNet, evaluated as a binary **acne vs non-acne** task

The goal is to train a classifier using only ACNE04 patches, test transfer to DermNet, and evaluate whether simple domain-gap mitigation methods improve cross-domain performance.

The main classifier family used in this project is **ResNet-18** with ImageNet-pretrained weights.

Experiments included:

1. **ResNet baseline**
2. **ResNet + standard augmentation**
3. **ResNet + Fourier Domain Adaptation (FDA)**

In addition, Grad-CAM is used to visualize model attention on DermNet examples.

---

## Recovering Data and Outputs After Clone

This repository does **not** include the large dataset folders, generated patch datasets, or trained model outputs.  
To keep the repository lightweight, the following folders were removed from Git tracking and added to `.gitignore`:

- `data/`
- `part2_data/`
- `outputs/`

If you clone this repository on a new machine, you will need to recreate these folders locally.

### Why these folders are missing

They were removed from tracking with:

```bash
git rm -r --cached data
git rm -r --cached part2_data
git rm -r --cached outputs

---

## Copying ACNE04 from Part 1 into Part 2

If you already downloaded and used ACNE04 in **Part 1**, you do **not** need to download it again.  
You only need to copy the dataset folder from your Part 1 project into your Part 2 project.

### Source folder from Part 1

Copy this folder:

```text id="r33o7a"
acne_detection/data/acne04_yolo

---

## Folder Structure

A recommended project structure is:

```text
acne_part2/
├── data/
│   ├── acne04_yolo/
│   │   ├── train/
│   │   ├── valid/
│   │   ├── test/
│   │   └── data.yaml
│   └── dermnet/
│       ├── raw/
│       ├── dev_20_unlabeled/
│       └── test_binary/
├── part2_data/
│   └── acne04_patches/
│       ├── train/
│       │   ├── acne/
│       │   └── non_acne/
│       ├── val/
│       │   ├── acne/
│       │   └── non_acne/
│       └── test/
│           ├── acne/
│           └── non_acne/
├── outputs/
│   ├── classifier/
│   ├── classifier_aug/
│   ├── classifier_fda/
│   ├── gradcam/
│   └── evaluation/
├── scripts/
│   ├── make_acne04_patches.py
│   ├── check_acne04_patches.py
│   ├── visualize_acne04_patches.py
│   ├── load_patch_dataset.py
│   ├── train_classifier.py
│   ├── train_classifier_aug.py
│   ├── train_classifier_fda.py
│   ├── evaluate_classifier.py
│   ├── prepare_dermnet.py
│   ├── evaluate_dermnet.py
│   ├── evaluate_dermnet_thresholds.py
│   ├── gradcam_dermnet.py
│   └── fda.py
├── part2_results_live_models.ipynb
└── README.md
```

---

## Datasets

## 1. ACNE04

ACNE04 is used to build the training dataset for classification.

The original dataset is in YOLO object detection format, with lesion bounding boxes.

### Patch construction

From ACNE04, we create:

- **positive patches (acne):** square crops centered on acne lesions
- **negative patches (non_acne):** square crops sampled from clear-skin regions with minimal overlap with lesion boxes

The generated binary patch dataset is balanced across acne and non-acne classes.

Example patch counts:

- train: 39,714 acne / 39,713 non_acne
- val: 3,425 acne / 3,416 non_acne
- test: 1,737 acne / 1,737 non_acne

## 2. DermNet

DermNet is downloaded from Kaggle and used as the **cross-domain target dataset**.

### Required setup

Download the full dataset, not just acne images, because the binary evaluation requires:

- **acne**
- **non-acne** = all remaining skin-condition classes

Place the raw download into:

```text
data/dermnet/raw
```

Then use the preparation script to:

- copy **20 unlabeled training images** into `data/dermnet/dev_20_unlabeled`
- convert the full DermNet test split into:
  - `data/dermnet/test_binary/acne`
  - `data/dermnet/test_binary/non_acne`

---

## Environment Setup

Recommended environment:

- Python 3.10–3.12
- CUDA-enabled PyTorch if using GPU

Install required packages:

```bash
python -m pip install --upgrade pip
python -m pip install torch torchvision torchaudio
python -m pip install pandas matplotlib pillow tqdm scikit-learn
```

If using the FDA experiment:

```bash
python -m pip install numpy
```

---

## Step-by-Step Pipeline

## Step 1: Copy ACNE04 into Part 2

If ACNE04 already exists from Part 1, copy:

```text
acne_detection/data/acne04_yolo
```

into:

```text
acne_part2/data/acne04_yolo
```

---

## Step 2: Generate ACNE04 classification patches

Run:

```bash
python scripts/make_acne04_patches.py
python scripts/check_acne04_patches.py
python scripts/visualize_acne04_patches.py
python scripts/load_patch_dataset.py
```

What these do:

- build acne / non-acne patch folders
- verify sample counts
- visually inspect the generated patches
- confirm the dataset loads correctly

---

## Step 3: Train the baseline classifier

Train the baseline ResNet-18:

```bash
python scripts/train_classifier.py
```

This saves:

```text
outputs/classifier/best.pt
outputs/classifier/last.pt
```

---

## Step 4: Evaluate baseline on ACNE04

```bash
python scripts/evaluate_classifier.py
```

This reports:
- Accuracy
- Precision
- Recall
- F1-score
- AUROC
- confusion matrix

---

## Step 5: Prepare DermNet

Download DermNet from Kaggle and unzip into:

```text
data/dermnet/raw
```

Then run:

```bash
python scripts/prepare_dermnet.py
```

This script:
- selects 20 unlabeled development images from the DermNet training split
- builds the binary DermNet test set:
  - acne
  - non_acne

---

## Step 6: Evaluate baseline on DermNet

```bash
python scripts/evaluate_dermnet.py
```

To inspect threshold behavior and class imbalance effects:

```bash
python scripts/evaluate_dermnet_thresholds.py
```

This reports:
- Accuracy
- Precision
- Recall
- Specificity
- F1-score
- AUROC
- balanced accuracy
- threshold sweep

---

## Step 7: Augmentation-only experiment

Train the augmentation model:

```bash
python scripts/train_classifier_aug.py
```

Then evaluate it on DermNet by pointing the evaluation scripts to:

```text
outputs/classifier_aug/best.pt
```

---

## Step 8: FDA experiment

FDA uses the 20 unlabeled DermNet images as target-style references.

Train the FDA model:

```bash
python scripts/train_classifier_fda.py
```

Then evaluate it on DermNet by pointing the evaluation scripts to:

```text
outputs/classifier_fda/best.pt
```

---

## Step 9: Grad-CAM visualizations

To generate Grad-CAM visualizations on DermNet:

```bash
python scripts/gradcam_dermnet.py
```

Recommended final set of 10 visualizations:
- 4 correct acne predictions
- 2 correct non-acne predictions
- 2 false positives
- 2 false negatives

Grad-CAM outputs are saved into:

```text
outputs/gradcam/
```

---

## Main Findings

### 1. Baseline ResNet-18
- very strong in-domain ACNE04 patch performance
- transferred partially to DermNet
- best overall balanced behavior among the tested ResNet variants

### 2. Augmentation-only ResNet
- did not improve transfer
- slightly reduced AUROC

### 3. ResNet + FDA
- dramatically increased recall on DermNet
- but became highly biased toward predicting acne
- did not improve AUROC
- reduced specificity and balanced accuracy

### Interpretation
The main domain gap is not just a simple appearance-style mismatch. FDA improved acne sensitivity, but did not improve true acne vs non-acne separation. In this project, the baseline model remained the most balanced transfer model.

---

## Metrics to Report

For ACNE04:
- Accuracy
- F1-score
- AUROC

For DermNet:
- Accuracy
- F1-score
- AUROC
- Specificity
- Balanced accuracy
- threshold-sweep behavior

Because DermNet is highly imbalanced in the binary acne vs non-acne setup, **balanced accuracy** and **specificity** are especially important.

---

## Notebook

Use the notebook:

```text
part2_results_live_models.ipynb
```

to:
- evaluate saved models directly
- generate summary tables
- visualize ROC curves and AUROC
- inspect threshold sweeps
- draft the results section

---

## Submission Checklist

### Source code
- organized under `scripts/`
- runnable from project root

### 1–2 page document
Should include:
- model selection rationale
- preprocessing steps
- training details
- evaluation results
- summary of findings
- challenges and reflection

### README
This file explains:
- project setup
- dataset preparation
- training
- evaluation
- visualization

---

## Notes

- ACNE04 training patches are balanced, so class imbalance mainly appears in the DermNet evaluation stage.
- High DermNet accuracy alone can be misleading because the binary test set is heavily skewed toward acne.
- Use AUROC, specificity, and balanced accuracy to interpret transfer performance more honestly.

---

## Author

Cross-domain acne classification project using ACNE04 and DermNet.
