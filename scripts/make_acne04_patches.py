from pathlib import Path
import random
from PIL import Image

RANDOM_SEED = 42
random.seed(RANDOM_SEED)

DATA_ROOT = Path("data/acne04_yolo")
OUT_ROOT = Path("part2_data/acne04_patches")

SPLITS = ["train", "valid", "test"]

PATCH_SIZE = 224
POS_SCALE = 1.5
MIN_SIDE = 48
NEG_PER_POS = 1
MAX_NEG_TRIES = 50
NEG_IOU_THRESH = 0.05

def yolo_to_xyxy(xc, yc, bw, bh, img_w, img_h):
    x1 = (xc - bw / 2) * img_w
    y1 = (yc - bh / 2) * img_h
    x2 = (xc + bw / 2) * img_w
    y2 = (yc + bh / 2) * img_h
    return [x1, y1, x2, y2]

def clamp_box(box, img_w, img_h):
    x1, y1, x2, y2 = box
    x1 = max(0, min(x1, img_w))
    y1 = max(0, min(y1, img_h))
    x2 = max(0, min(x2, img_w))
    y2 = max(0, min(y2, img_h))
    return [x1, y1, x2, y2]

def make_square_crop(box, img_w, img_h, scale=1.5, min_side=48):
    x1, y1, x2, y2 = box
    bw = x2 - x1
    bh = y2 - y1
    cx = (x1 + x2) / 2
    cy = (y1 + y2) / 2

    side = max(scale * max(bw, bh), min_side)

    sx1 = cx - side / 2
    sy1 = cy - side / 2
    sx2 = cx + side / 2
    sy2 = cy + side / 2

    if sx1 < 0:
        sx2 -= sx1
        sx1 = 0
    if sy1 < 0:
        sy2 -= sy1
        sy1 = 0
    if sx2 > img_w:
        shift = sx2 - img_w
        sx1 -= shift
        sx2 = img_w
    if sy2 > img_h:
        shift = sy2 - img_h
        sy1 -= shift
        sy2 = img_h

    sx1 = max(0, sx1)
    sy1 = max(0, sy1)
    sx2 = min(img_w, sx2)
    sy2 = min(img_h, sy2)

    return [sx1, sy1, sx2, sy2]

def box_iou(box1, box2):
    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])

    inter_w = max(0.0, x2 - x1)
    inter_h = max(0.0, y2 - y1)
    inter = inter_w * inter_h

    area1 = max(0.0, box1[2] - box1[0]) * max(0.0, box1[3] - box1[1])
    area2 = max(0.0, box2[2] - box2[0]) * max(0.0, box2[3] - box2[1])

    union = area1 + area2 - inter
    if union <= 0:
        return 0.0
    return inter / union

def resize_patch(img, size=224):
    return img.resize((size, size), Image.BILINEAR)

def load_boxes(label_path, img_w, img_h):
    boxes = []
    if not label_path.exists():
        return boxes

    with open(label_path, "r") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            cls, xc, yc, bw, bh = line.split()
            cls = int(cls)
            xc = float(xc)
            yc = float(yc)
            bw = float(bw)
            bh = float(bh)

            box = yolo_to_xyxy(xc, yc, bw, bh, img_w, img_h)
            box = clamp_box(box, img_w, img_h)
            if box[2] > box[0] and box[3] > box[1]:
                boxes.append((cls, box))
    return boxes

def save_patch(image, crop_box, out_path):
    x1, y1, x2, y2 = crop_box
    patch = image.crop((int(x1), int(y1), int(x2), int(y2)))
    patch = resize_patch(patch, PATCH_SIZE)
    patch.save(out_path)

def sample_negative_crop(img_w, img_h, side, acne_boxes):
    if side > min(img_w, img_h):
        side = min(img_w, img_h)

    for _ in range(MAX_NEG_TRIES):
        x1 = random.uniform(0, img_w - side)
        y1 = random.uniform(0, img_h - side)
        x2 = x1 + side
        y2 = y1 + side
        candidate = [x1, y1, x2, y2]

        overlaps = [box_iou(candidate, box) for _, box in acne_boxes]
        if len(overlaps) == 0 or max(overlaps) <= NEG_IOU_THRESH:
            return candidate

    return None

def split_name_for_output(split):
    return "val" if split == "valid" else split

def main():
    for split in SPLITS:
        split_in = DATA_ROOT / split
        images_dir = split_in / "images"
        labels_dir = split_in / "labels"

        split_out = OUT_ROOT / split_name_for_output(split)
        acne_out = split_out / "acne"
        non_acne_out = split_out / "non_acne"
        acne_out.mkdir(parents=True, exist_ok=True)
        non_acne_out.mkdir(parents=True, exist_ok=True)

        pos_count = 0
        neg_count = 0

        image_paths = sorted([p for p in images_dir.iterdir() if p.suffix.lower() in [".jpg", ".jpeg", ".png"]])

        for img_path in image_paths:
            image = Image.open(img_path).convert("RGB")
            img_w, img_h = image.size
            label_path = labels_dir / f"{img_path.stem}.txt"

            acne_boxes = load_boxes(label_path, img_w, img_h)

            # positive patches
            for i, (_, box) in enumerate(acne_boxes):
                crop_box = make_square_crop(box, img_w, img_h, scale=POS_SCALE, min_side=MIN_SIDE)
                out_name = f"{img_path.stem}_pos_{i}.jpg"
                save_patch(image, crop_box, acne_out / out_name)
                pos_count += 1

                side = crop_box[2] - crop_box[0]

                # matched negative patches
                for j in range(NEG_PER_POS):
                    neg_crop = sample_negative_crop(img_w, img_h, side, acne_boxes)
                    if neg_crop is not None:
                        neg_name = f"{img_path.stem}_neg_{i}_{j}.jpg"
                        save_patch(image, neg_crop, non_acne_out / neg_name)
                        neg_count += 1

        print(f"{split}: saved {pos_count} acne patches and {neg_count} non_acne patches")

if __name__ == "__main__":
    main()