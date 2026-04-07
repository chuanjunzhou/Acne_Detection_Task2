from pathlib import Path

ROOT = Path("part2_data/acne04_patches")

for split in ["train", "val", "test"]:
    acne = list((ROOT / split / "acne").glob("*.jpg"))
    non_acne = list((ROOT / split / "non_acne").glob("*.jpg"))
    print(split)
    print("  acne:", len(acne))
    print("  non_acne:", len(non_acne))