from pathlib import Path
import random
import numpy as np
from PIL import Image


def load_target_images(target_dir):
    target_dir = Path(target_dir)
    image_paths = sorted(
        [p for p in target_dir.iterdir() if p.suffix.lower() in [".jpg", ".jpeg", ".png", ".bmp", ".webp"]]
    )
    images = []
    for p in image_paths:
        img = Image.open(p).convert("RGB")
        images.append(np.array(img).astype(np.float32))
    return images


def _replace_low_freq(src_amp, tgt_amp, beta=0.05):
    _, h, w = src_amp.shape
    b = int(np.floor(min(h, w) * beta))

    c_h = h // 2
    c_w = w // 2

    h1 = max(c_h - b, 0)
    h2 = min(c_h + b + 1, h)
    w1 = max(c_w - b, 0)
    w2 = min(c_w + b + 1, w)

    src_amp[:, h1:h2, w1:w2] = tgt_amp[:, h1:h2, w1:w2]
    return src_amp


def fda_source_to_target(src_img, tgt_img, beta=0.05):
    """
    src_img, tgt_img: numpy arrays H x W x C, float32 in [0,255]
    Returns transformed source image in H x W x C
    """
    if src_img.shape != tgt_img.shape:
        tgt_pil = Image.fromarray(np.clip(tgt_img, 0, 255).astype(np.uint8))
        tgt_pil = tgt_pil.resize((src_img.shape[1], src_img.shape[0]), Image.BILINEAR)
        tgt_img = np.array(tgt_pil).astype(np.float32)

    src = np.transpose(src_img, (2, 0, 1))
    tgt = np.transpose(tgt_img, (2, 0, 1))

    fft_src = np.fft.fft2(src, axes=(-2, -1))
    fft_tgt = np.fft.fft2(tgt, axes=(-2, -1))

    amp_src, pha_src = np.abs(fft_src), np.angle(fft_src)
    amp_tgt = np.abs(fft_tgt)

    amp_src_shift = np.fft.fftshift(amp_src, axes=(-2, -1))
    amp_tgt_shift = np.fft.fftshift(amp_tgt, axes=(-2, -1))

    amp_src_shift = _replace_low_freq(amp_src_shift, amp_tgt_shift, beta=beta)

    amp_src = np.fft.ifftshift(amp_src_shift, axes=(-2, -1))
    fft_src_new = amp_src * np.exp(1j * pha_src)

    src_in_trg = np.fft.ifft2(fft_src_new, axes=(-2, -1))
    src_in_trg = np.real(src_in_trg)

    src_in_trg = np.transpose(src_in_trg, (1, 2, 0))
    src_in_trg = np.clip(src_in_trg, 0, 255).astype(np.uint8)
    return src_in_trg


class FDATransform:
    def __init__(self, target_dir, beta=0.05, p=0.5):
        self.target_images = load_target_images(target_dir)
        self.beta = beta
        self.p = p

    def __call__(self, pil_img):
        if len(self.target_images) == 0 or random.random() > self.p:
            return pil_img

        src = np.array(pil_img).astype(np.float32)
        tgt = random.choice(self.target_images)
        out = fda_source_to_target(src, tgt, beta=self.beta)
        return Image.fromarray(out)