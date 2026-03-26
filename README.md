# Binary Mask Generation for Medical Image Segmentation

Automated binary mask generation pipeline for grayscale medical images using classical computer vision techniques (Otsu thresholding + morphological operations). Used as preprocessing for segmentation model training.

---

## 📌Overview

This notebook processes a labeled image dataset (train/test split with class subdirectories) and generates binary masks for each image. Masks are saved in a mirrored directory structure under `/content/masks/`.

---

##  ⚙️Pipeline

1. **Grayscale conversion** – Images are read as grayscale
2. **Resize** – All images resized to `256×256`
3. **Gaussian Blur** – Noise reduction before thresholding
4. **Otsu Thresholding** – Automatic global threshold selection
5. **Morphological Closing** – Fills small holes in the mask
6. **Morphological Opening** – Removes small noise artifacts
7. **Binarization** – Final mask values set to 0 or 255

---

## 📂Dataset Structure Expected
```
/content/
├── train/
│   ├── Class_1/
│   ├── Class_2/
│   └── Class_3/
└── test/
    ├── Class_1/
    ├── Class_2/
    └── Class_3/
```

**Supported formats:** `.png`, `.jpg`, `.jpeg`, `.tif`, `.tiff`

---

## 📁Output Structure
```
/content/masks/
├── train/
│   ├── Class_1/
│   ├── Class_2/
│   └── Class_3/
└── test/
    ├── Class_1/
    ├── Class_2/
    └── Class_3/
```

---

## Requirements
```
torch
opencv-python
numpy
matplotlib
tqdm
```

---

## 🔧Usage

1. Mount your dataset at `/content/` (Google Colab recommended — T4 GPU)
2. Update `TRAIN_ROOT` and `TEST_ROOT` paths if needed
3. Update `CLASS_MAPPING` and `CLASS_NAMES` to match your dataset classes
4. Run all cells — masks will be saved automatically
5. A sample visualization is saved to `/content/mask_samples.png`

---

## 🚀Configuration

| Variable | Default | Description |
|---|---|---|
| `IMG_SIZE` | `(256, 256)` | Resize target for all images |
| `SEED` | `42` | Random seed for reproducibility |
| `CLASS_MAPPING` | `Class_1/2/3 → 0/1/2` | Class name to label index mapping |

---

## 🩺Use Cases
1. Medical image segmentation pretraining
2. Weakly-supervised segmentation
3. Dataset bootstrapping when ground-truth masks are unavailable
4. Rapid prototyping of CV-based pipelines



