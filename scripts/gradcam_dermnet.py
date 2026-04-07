
from pathlib import Path
import torch
import torch.nn as nn
from torchvision import datasets, transforms, models
from PIL import Image
import matplotlib.pyplot as plt
import numpy as np

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

DATA_ROOT = Path("data/dermnet/test_binary")
MODEL_PATH = Path("outputs/classifier/best.pt")   # change as needed
#MODEL_PATH = Path("outputs/classifier_fda/best.pt")
#MODEL_PATH = Path("outputs/classifier_aug/best.pt")

IMG_SIZE = 224
OUT_DIR = Path("outputs/gradcam")
OUT_DIR.mkdir(parents=True, exist_ok=True)

def build_model_resnet():
    weights = models.ResNet18_Weights.DEFAULT
    model = models.resnet18(weights=weights)
    model.fc = nn.Linear(model.fc.in_features, 2)
    target_layer = model.layer4[-1]
    return model.to(DEVICE), target_layer

def overlay_heatmap_on_image(img_np, cam, alpha=0.45):
    cam = np.clip(cam, 0, 1)

    cam_img = Image.fromarray((cam * 255).astype(np.uint8))
    cam_img = cam_img.resize((img_np.shape[1], img_np.shape[0]), Image.BILINEAR)
    cam = np.array(cam_img).astype(np.float32) / 255.0

    heatmap = plt.cm.jet(cam)[..., :3]
    overlay = (1 - alpha) * img_np + alpha * heatmap
    return np.clip(overlay, 0, 1), cam

class GradCAM:
    def __init__(self, model, target_layer):
        self.model = model
        self.target_layer = target_layer
        self.activations = None
        self.gradients = None
        self._register_hooks()

    def _register_hooks(self):
        def forward_hook(module, inp, out):
            self.activations = out.detach()

        def backward_hook(module, grad_input, grad_output):
            self.gradients = grad_output[0].detach()

        self.target_layer.register_forward_hook(forward_hook)
        self.target_layer.register_full_backward_hook(backward_hook)

    def __call__(self, x, class_idx):
        self.model.zero_grad()
        logits = self.model(x)
        score = logits[:, class_idx].sum()
        score.backward(retain_graph=True)

        grads = self.gradients[0]
        acts = self.activations[0]

        weights = grads.mean(dim=(1, 2), keepdim=True)
        cam = (weights * acts).sum(dim=0)
        cam = torch.relu(cam)
        cam = cam - cam.min()
        cam = cam / (cam.max() + 1e-8)
        return cam.cpu().numpy()

def main():
    tfm = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
    ])
    ds = datasets.ImageFolder(DATA_ROOT, transform=tfm)
    print("Classes:", ds.classes)
    print("Size:", len(ds))
    print("Using model:", MODEL_PATH.resolve())

    model, target_layer = build_model_resnet()
    model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
    model.eval()

    gradcam = GradCAM(model, target_layer)

    selected = []
    with torch.no_grad():
        for idx in range(len(ds)):
            x, y = ds[idx]
            logits = model(x.unsqueeze(0).to(DEVICE))
            probs = torch.softmax(logits, dim=1)[0]
            pred = int(torch.argmax(probs).item())
            score = float(probs[0].item())  # acne probability if classes=['acne','non_acne']
            selected.append((idx, y, pred, score))

    tp = [t for t in selected if t[1] == 0 and t[2] == 0]
    tn = [t for t in selected if t[1] == 1 and t[2] == 1]
    fp = [t for t in selected if t[1] == 1 and t[2] == 0]
    fn = [t for t in selected if t[1] == 0 and t[2] == 1]

    chosen = tp[:4] + tn[:2] + fp[:2] + fn[:2]
    if len(chosen) < 10:
        remaining = [t for t in selected if t not in chosen]
        chosen += remaining[:10-len(chosen)]

    fig, axes = plt.subplots(len(chosen), 3, figsize=(11, 3 * len(chosen)))
    if len(chosen) == 1:
        axes = np.expand_dims(axes, 0)

    for row, (idx, y, pred, score) in enumerate(chosen):
        x, _ = ds[idx]
        img_np = np.transpose(x.numpy(), (1, 2, 0))
        cam = gradcam(x.unsqueeze(0).to(DEVICE), pred)
        cam = gradcam(x.unsqueeze(0).to(DEVICE), pred)
        overlay, cam_resized = overlay_heatmap_on_image(img_np, cam)

        
        true_name = ds.classes[y]
        pred_name = ds.classes[pred]
        outcome = "correct" if y == pred else "wrong"


        axes[row, 0].imshow(img_np)
        axes[row, 0].set_title(f"Original\ntrue={true_name}")

        axes[row, 1].imshow(cam_resized, cmap="jet")
        axes[row, 1].set_title(f"Grad-CAM\npred={pred_name}")

        axes[row, 2].imshow(overlay)
        axes[row, 2].set_title(f"Overlay\np(acne)={score:.3f} | {outcome}")

        for c in range(3):
            axes[row, c].axis("off")

    plt.tight_layout()
    summary_path = OUT_DIR / "gradcam_grid_base.png"
    plt.savefig(summary_path, dpi=200, bbox_inches="tight")
    print("Saved grid to:", summary_path)
    plt.show()

if __name__ == "__main__":
    main()
