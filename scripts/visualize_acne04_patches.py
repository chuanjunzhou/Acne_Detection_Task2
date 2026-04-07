from pathlib import Path
import random
import matplotlib.pyplot as plt
from PIL import Image

ROOT = Path("part2_data/acne04_patches/train")
random.seed(42)

def sample_images(folder, k=6):
    files = list(folder.glob("*.jpg"))
    return random.sample(files, min(k, len(files)))

acne_samples = sample_images(ROOT / "acne", 6)
non_acne_samples = sample_images(ROOT / "non_acne", 6)

plt.figure(figsize=(12, 5))
for i, p in enumerate(acne_samples, 1):
    img = Image.open(p)
    plt.subplot(2, 6, i)
    plt.imshow(img)
    plt.title("acne")
    plt.axis("off")

for i, p in enumerate(non_acne_samples, 1):
    img = Image.open(p)
    plt.subplot(2, 6, 6 + i)
    plt.imshow(img)
    plt.title("non_acne")
    plt.axis("off")

plt.tight_layout()
plt.show()