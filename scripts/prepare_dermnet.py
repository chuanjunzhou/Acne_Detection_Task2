from pathlib import Path
import shutil
import random

random.seed(42)

RAW_ROOT = Path("data/dermnet/raw")
OUT_ROOT = Path("data/dermnet")
DEV_COUNT = 20

ACNE_KEYWORDS = ["acne"]

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def is_image_file(path):
    return path.suffix.lower() in IMAGE_EXTS


def find_split_dirs(root):
    candidates = {}
    for split_name in ["train", "test", "val", "valid"]:
        for p in root.rglob("*"):
            if p.is_dir() and p.name.lower() == split_name:
                candidates[split_name] = p
                break
    return candidates


def is_acne_folder(folder_name):
    name = folder_name.lower()
    return any(k in name for k in ACNE_KEYWORDS)


def copy_files(files, out_dir):
    out_dir.mkdir(parents=True, exist_ok=True)
    for src in files:
        dst = out_dir / src.name
        stem = src.stem
        suffix = src.suffix
        i = 1
        while dst.exists():
            dst = out_dir / f"{stem}_{i}{suffix}"
            i += 1
        shutil.copy2(src, dst)


def main():
    print("RAW_ROOT exists:", RAW_ROOT.exists(), RAW_ROOT.resolve())
    split_dirs = find_split_dirs(RAW_ROOT)
    print("Found splits:", {k: str(v) for k, v in split_dirs.items()})

    if "train" not in split_dirs or "test" not in split_dirs:
        raise RuntimeError("Could not find train/test folders inside data/dermnet/raw")

    train_dir = split_dirs["train"]
    test_dir = split_dirs["test"]

    train_class_dirs = [p for p in train_dir.iterdir() if p.is_dir()]
    test_class_dirs = [p for p in test_dir.iterdir() if p.is_dir()]

    print("\nTrain classes:")
    for p in train_class_dirs:
        print(" -", p.name)

    acne_train_dirs = [p for p in train_class_dirs if is_acne_folder(p.name)]
    acne_test_dirs = [p for p in test_class_dirs if is_acne_folder(p.name)]

    if len(acne_train_dirs) == 0 or len(acne_test_dirs) == 0:
        raise RuntimeError("Could not identify the acne class folder automatically.")

    print("\nDetected acne class folders:")
    print("Train:", [p.name for p in acne_train_dirs])
    print("Test :", [p.name for p in acne_test_dirs])

    # 20 unlabeled development images from training set
    all_train_images = []
    for class_dir in train_class_dirs:
        all_train_images.extend([p for p in class_dir.rglob("*") if p.is_file() and is_image_file(p)])

    dev_samples = random.sample(all_train_images, min(DEV_COUNT, len(all_train_images)))
    copy_files(dev_samples, OUT_ROOT / "dev_20_unlabeled")
    print(f"\nSaved {len(dev_samples)} unlabeled development images.")

    # Build binary test set
    acne_test_images = []
    non_acne_test_images = []

    for class_dir in test_class_dirs:
        imgs = [p for p in class_dir.rglob("*") if p.is_file() and is_image_file(p)]
        if is_acne_folder(class_dir.name):
            acne_test_images.extend(imgs)
        else:
            non_acne_test_images.extend(imgs)

    copy_files(acne_test_images, OUT_ROOT / "test_binary" / "acne")
    copy_files(non_acne_test_images, OUT_ROOT / "test_binary" / "non_acne")

    print(f"Saved test_binary/acne: {len(acne_test_images)}")
    print(f"Saved test_binary/non_acne: {len(non_acne_test_images)}")


if __name__ == "__main__":
    main()