import os
import torch
import random
import numpy as np
import cv2
from pathlib import Path
from tqdm import tqdm
import matplotlib.pyplot as plt

SEED = 42
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print(DEVICE)

BASE_PATH   = Path("/content/") #Path of the dataset
TRAIN_ROOT  = BASE_PATH / "/content/train"  #train path
TEST_ROOT   = BASE_PATH / "/content/test"   #test path
OUT_MASK_ROOT = Path("/content/masks")
OUT_MASK_ROOT.mkdir(parents=True, exist_ok=True)

IMG_EXTS = {".png", ".jpg", ".jpeg", ".tif", ".tiff"}
IMG_SIZE = (256, 256)

CLASS_MAPPING = {"Class_1": 0, "Class_2": 1, "Class_3": 2}
NUM_CLASSES   = len(CLASS_MAPPING)
CLASS_NAMES   = ["Class 1", "Class 2", "Class 3"]

def seed_everything(s=SEED):
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(s)

seed_everything()
print(f"Device: {DEVICE} | IMG_SIZE: {IMG_SIZE} | Classes: {CLASS_NAMES}")

def make_mask_from_image(img_path: Path, out_mask_path: Path) -> bool:
    try:
        img = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
        if img is None:
            print(f"Warning: could not read {img_path}")
            return False
        img  = cv2.resize(img, IMG_SIZE, interpolation=cv2.INTER_AREA)
        blur = cv2.GaussianBlur(img, (5, 5), 0)
        _, thresh = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        mask = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel, iterations=2)
        mask = cv2.morphologyEx(mask,   cv2.MORPH_OPEN,  kernel, iterations=1)
        mask[mask > 0] = 255
        cv2.imwrite(str(out_mask_path), mask)
        return True
    except Exception as e:
        print(f"Error processing {img_path}: {e}")
        return False

def generate_masks_for_root(root: Path, out_base: Path):
    if not root.exists():
        print(f"Warning: {root} does not exist. Skipping.")
        return 0, 0
    class_dirs = sorted([p for p in root.iterdir() if p.is_dir()])
    if not class_dirs:
        print(f"No class directories found in {root}")
        return 0, 0
    total_images = total_generated = 0
    for class_dir in class_dirs:
        out_dir = out_base / root.name / class_dir.name
        out_dir.mkdir(parents=True, exist_ok=True)
        files = [p for p in class_dir.rglob("*") if p.suffix.lower() in IMG_EXTS]
        total_images += len(files)
        for img_path in tqdm(files, desc=f"{root.name}/{class_dir.name}", leave=False):
            out_mask_path = out_dir / img_path.name
            if out_mask_path.exists():
                total_generated += 1
                continue
            if make_mask_from_image(img_path, out_mask_path):
                total_generated += 1
    return total_images, total_generated

print("Generating masks!")
train_img_count, train_mask_count = generate_masks_for_root(TRAIN_ROOT, OUT_MASK_ROOT)
print(f"  Training : {train_mask_count}/{train_img_count}")
test_img_count,  test_mask_count  = generate_masks_for_root(TEST_ROOT,  OUT_MASK_ROOT)
print(f"  Testing  : {test_mask_count}/{test_img_count}")

def count_files(root: Path, mask_base: Path):
    if not root.exists():
        return 0, 0
    total_img = total_mask = 0
    for class_dir in sorted([p for p in root.iterdir() if p.is_dir()]):
        total_img  += len([p for p in class_dir.rglob("*") if p.suffix.lower() in IMG_EXTS])
        mask_dir    = mask_base / root.name / class_dir.name
        total_mask += len([p for p in mask_dir.rglob("*") if mask_dir.exists() and p.suffix.lower() in IMG_EXTS])
    return total_img, total_mask

train_imgs, train_masks = count_files(TRAIN_ROOT, OUT_MASK_ROOT)
test_imgs,  test_masks  = count_files(TEST_ROOT,  OUT_MASK_ROOT)
print(f"TRAINING  -> Images: {train_imgs:4d} | Masks: {train_masks:4d}")
print(f"TESTING   -> Images: {test_imgs:4d}  | Masks: {test_masks:4d}")
print(f"TOTAL     -> Images: {train_imgs+test_imgs:4d} | Masks: {train_masks+test_masks:4d}")
if train_masks == train_imgs and test_masks == test_imgs:
    print("SUCCESS: all masks generated.")
else:
    print("WARNING: some masks missing.")

def visualize_samples(root: Path, mask_base: Path, n_samples=6):
    pairs = []
    for class_dir in sorted([p for p in root.iterdir() if p.is_dir()]):
        mask_dir  = mask_base / root.name / class_dir.name
        img_files = [p for p in class_dir.rglob("*") if p.suffix.lower() in IMG_EXTS]
        for img_path in img_files:
            mask_path = mask_dir / img_path.name
            if mask_path.exists():
                pairs.append((img_path, mask_path, class_dir.name))
            if len(pairs) >= n_samples:
                break
        if len(pairs) >= n_samples:
            break
    if not pairs:
        print("No image-mask pairs found for visualization")
        return
    fig, axes = plt.subplots(2, len(pairs), figsize=(3 * len(pairs), 6))
    if len(pairs) == 1:
        axes = axes.reshape(-1, 1)
    for idx, (img_path, mask_path, class_name) in enumerate(pairs):
        img  = cv2.imread(str(img_path),  cv2.IMREAD_GRAYSCALE)
        mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
        axes[0, idx].imshow(img,  cmap="gray"); axes[0, idx].set_title(f"{class_name}\n{img_path.name}", fontsize=8); axes[0, idx].axis("off")
        axes[1, idx].imshow(mask, cmap="gray"); axes[1, idx].set_title("Mask", fontsize=8);                             axes[1, idx].axis("off")
    plt.tight_layout()
    plt.savefig("/content/mask_samples.png", dpi=150, bbox_inches="tight")
    plt.show()

visualize_samples(TRAIN_ROOT, OUT_MASK_ROOT, n_samples=6)
print("Masking complete.")