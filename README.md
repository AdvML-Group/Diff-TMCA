# Diff-TMCA

Official Repository for Paper: **Diff-TMCA: Transferable and Imperceptible Diffusion Attacks via Multi-View Guidance and Temporal Smoothing**

## Overview

Diff-TMCA is a non-parametric diffusion-based adversarial attack framework that combines multi-view collaborative adversarial guidance and dual-scale temporal perturbation smoothing to improve transferability and visual imperceptibility.

We further propose Diff-TMCA-EM, which employs multi-surrogate collaborative guidance and semantic spatial masking.

<img src="./Diff-TMCA_overview.pdf" width="95%"/>

## Dataset

We use the [ImageNet-compatible Dataset](https://github.com/cleverhans-lab/cleverhans/tree/master/cleverhans_v3.1.0/examples/nips17_adversarial_competition/dataset), which contains 1,000 images.

Please place the dataset in `./dataset`.

## Environment

The main dependencies are:

```bash
torch
torchvision
timm
numpy
scikit-image
opencv-python
pillow
torchcam
```

## Craft Adversarial Examples

For Diff-TMCA, please run:

```bash
CUDA_VISIBLE_DEVICES=0 python main_Diff_TMCA.py
```

For Diff-TMCA-EM, please run:

```bash
CUDA_VISIBLE_DEVICES=0 python main_Diff_TMCA_EM.py
```

## Test Adversarial Examples

```bash
CUDA_VISIBLE_DEVICES=0 python eval_all.py
```

## Contact

Thank you for your interest in our work! If you have any questions or suggestions, please feel free to open an issue or contact us directly:

cuijizhe@stu.cqut.edu.cn
