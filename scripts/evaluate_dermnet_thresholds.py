from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms, models
from sklearn.metrics import roc_auc_score

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

DATA_ROOT = Path("data/dermnet/test_binary")

# Change this to compare models:
#MODEL_PATH = Path("outputs/classifier/best.pt")
MODEL_PATH = Path("outputs/classifier_fda/best.pt")

IMG_SIZE = 224
BATCH_SIZE = 64
NUM_WORKERS = 0


def build_model():
    weights = models.ResNet18_Weights.DEFAULT
    model = models.resnet18(weights=weights)
    model.fc = nn.Linear(model.fc.in_features, 2)
    return model.to(DEVICE)


def confusion_from_preds(y_true, y_pred):
    tp = sum((yt == 1 and yp == 1) for yt, yp in zip(y_true, y_pred))
    tn = sum((yt == 0 and yp == 0) for yt, yp in zip(y_true, y_pred))
    fp = sum((yt == 0 and yp == 1) for yt, yp in zip(y_true, y_pred))
    fn = sum((yt == 1 and yp == 0) for yt, yp in zip(y_true, y_pred))
    return tp, tn, fp, fn


def compute_metrics_from_threshold(y_true, y_score, threshold):
    y_pred = [1 if s >= threshold else 0 for s in y_score]
    tp, tn, fp, fn = confusion_from_preds(y_true, y_pred)

    accuracy = (tp + tn) / max(tp + tn + fp + fn, 1)
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    specificity = tn / max(tn + fp, 1)
    balanced_accuracy = (recall + specificity) / 2
    f1 = 2 * precision * recall / max(precision + recall, 1e-12)

    return {
        "threshold": threshold,
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "specificity": specificity,
        "balanced_accuracy": balanced_accuracy,
        "f1": f1,
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
    }


def main():
    transform = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
    ])

    test_ds = datasets.ImageFolder(DATA_ROOT, transform=transform)
    test_loader = DataLoader(
        test_ds,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
    )

    print("Using model:", MODEL_PATH.resolve())
    print("Classes:", test_ds.classes)
    print("DermNet test size:", len(test_ds))

    model = build_model()
    model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
    model.eval()

    y_true = []
    y_score = []

    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(DEVICE)
            logits = model(images)
            probs = torch.softmax(logits, dim=1)[:, 1]

            y_true.extend(labels.tolist())
            y_score.extend(probs.cpu().tolist())

    auroc = roc_auc_score(y_true, y_score)
    print(f"\nAUROC: {auroc:.4f}\n")

    thresholds = np.arange(0.05, 1.00, 0.05)

    results = []
    for t in thresholds:
        metrics = compute_metrics_from_threshold(y_true, y_score, float(t))
        results.append(metrics)

    print("Threshold sweep")
    print("-" * 95)
    print(f"{'thr':>5} {'acc':>7} {'prec':>7} {'rec':>7} {'spec':>7} {'bal_acc':>9} {'f1':>7}")
    print("-" * 95)
    for r in results:
        print(
            f"{r['threshold']:>5.2f} "
            f"{r['accuracy']:>7.4f} "
            f"{r['precision']:>7.4f} "
            f"{r['recall']:>7.4f} "
            f"{r['specificity']:>7.4f} "
            f"{r['balanced_accuracy']:>9.4f} "
            f"{r['f1']:>7.4f}"
        )

    best_bal = max(results, key=lambda x: x["balanced_accuracy"])
    best_f1 = max(results, key=lambda x: x["f1"])

    print("\nBest by balanced accuracy")
    print(best_bal)

    print("\nBest by F1")
    print(best_f1)

    default = compute_metrics_from_threshold(y_true, y_score, 0.50)
    print("\nMetrics at threshold 0.50")
    print(default)


if __name__ == "__main__":
    main()