# Part 2 Short Report: Cross-Domain Acne Classification

## Model Selection Rationale

For cross-domain acne classification, I selected **ResNet-18** as the main classifier backbone. This choice was motivated by three practical reasons. First, the task is binary classification on cropped patches rather than object detection, so a pretrained image classifier is a natural baseline. Second, ResNet-18 is lightweight, stable to train, and easy to interpret with Grad-CAM. Third, it provides a strong transfer-learning baseline for comparing domain adaptation strategies without introducing too much implementation complexity.

To study the domain gap between ACNE04 and DermNet, I evaluated three variants:
1. **ResNet baseline**
2. **ResNet + standard augmentation**
3. **ResNet + FDA (Fourier Domain Adaptation)**

The baseline model tested how far a straightforward ACNE04-trained classifier could transfer. The augmentation model tested whether simple robustness-based transformations were enough to improve transfer. The FDA model tested whether style-based adaptation using unlabeled DermNet examples could better align the source and target domains.

## Preprocessing Steps

ACNE04 originally provides acne lesion bounding boxes in YOLO object-detection format. To create a classification dataset, I generated binary image patches:
- **acne patches** were cropped around lesion bounding boxes with added local skin context
- **non_acne patches** were sampled from nearby clear-skin regions with minimal overlap with lesion boxes

All patches were resized to a common resolution and split into train, validation, and test folders. The final patch dataset was approximately balanced between acne and non-acne classes.

For DermNet, I downloaded the full dataset and converted the test split into a binary acne vs non-acne task. I also used 20 unlabeled training images during development to inspect the target-domain appearance and, in the FDA experiment, as unlabeled target-style references.

## Training Details and Evaluation

The classifiers were trained using ImageNet-pretrained ResNet-18 with a binary output head. The baseline used only resize and tensor conversion. The augmentation experiment added random crop/scale variation, brightness and contrast jitter, blur, and flipping. The FDA experiment used Fourier Domain Adaptation to inject low-frequency style information from DermNet into ACNE04 patches during training.

On the in-domain ACNE04 patch test set, the baseline achieved very strong performance, with test accuracy around **94.3%**. This showed that the classifier learned the acne vs non-acne distinction well within the source domain.

On DermNet, however, the cross-domain problem was harder. The baseline achieved moderate transfer with an AUROC around **0.613**. Standard augmentation did not improve transfer and slightly reduced AUROC. FDA greatly increased acne recall and produced higher thresholded accuracy and F1-score, but threshold-sweep analysis showed that it did so by predicting acne for nearly all images. As a result, FDA sharply reduced specificity and did not improve AUROC or balanced accuracy.

Because the binary DermNet test set was highly imbalanced toward acne, I used **specificity**, **balanced accuracy**, and **AUROC** in addition to accuracy and F1-score. These metrics gave a more honest picture of transfer than thresholded accuracy alone.

## Summary of Findings and Challenges

The main finding is that the **baseline ResNet-18 provided the most balanced cross-domain transfer** among the tested models. Augmentation alone did not reduce the domain gap, and FDA improved sensitivity but made the classifier overly biased toward the acne class. This suggests that the domain shift between ACNE04 and DermNet is not only a matter of simple appearance style. Instead, the datasets differ more fundamentally in framing, lesion context, image quality, and non-acne disease appearance.

One major challenge was **class imbalance** in the DermNet binary test set. High accuracy and F1-score could be achieved simply by predicting acne very often, so balanced metrics were necessary to avoid misleading conclusions. Another challenge was that adaptation methods that improved recall did not necessarily improve true class separability. Overall, the experiments show that cross-domain acne classification remains difficult even when source-domain performance is strong.

Future improvements could include stronger feature backbones, better probability calibration, more diverse source patches, or adaptation methods that preserve class boundaries rather than only low-level appearance.
