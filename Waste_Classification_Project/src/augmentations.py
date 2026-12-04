"""
Data Augmentation Module for Municipal Solid Waste Classification
Implements standard spatial/color augmentations, MixUp, and CutMix.
Validation and testing pipelines strictly remain untouched (deterministic resize + normalize).
"""

import numpy as np
import torch
import torchvision.transforms as transforms
from PIL import Image
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# ImageNet normalization standard
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

def get_train_transforms(image_size: int = 224) -> transforms.Compose:
    """
    Constructs data augmentation pipeline for training images.
    Includes:
    - Random Resized Crop (80%-100% scale)
    - Random Horizontal Flip (50% prob)
    - Random Rotation (+- 15 degrees)
    - Color Jitter (brightness, contrast, saturation, hue)
    - Random Affine (translation, scaling)
    - Normalization with ImageNet statistics
    """
    return transforms.Compose([
        transforms.RandomResizedCrop(image_size, scale=(0.8, 1.0)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(degrees=15),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.05),
        transforms.RandomAffine(degrees=0, translate=(0.08, 0.08), scale=(0.95, 1.05)),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)
    ])

def get_eval_transforms(image_size: int = 224) -> transforms.Compose:
    """
    Constructs deterministic pipeline for Validation and Testing images.
    Strictly untouched by stochastic transformations:
    - Resize to fixed dimensions (224x224)
    - Convert to PyTorch Tensor
    - Normalization with ImageNet statistics
    """
    return transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)
    ])

def rand_bbox(size, lam):
    """
    Generates a random bounding box for CutMix.
    size: (B, C, H, W)
    lam: cutting ratio from Beta distribution
    """
    W = size[3]
    H = size[2]
    cut_rat = np.sqrt(1. - lam)
    cut_w = int(W * cut_rat)
    cut_h = int(H * cut_rat)

    # Uniform random center of bounding box
    cx = np.random.randint(W)
    cy = np.random.randint(H)

    bbx1 = np.clip(cx - cut_w // 2, 0, W)
    bby1 = np.clip(cy - cut_h // 2, 0, H)
    bbx2 = np.clip(cx + cut_w // 2, 0, W)
    bby2 = np.clip(cy + cut_h // 2, 0, H)

    return bbx1, bby1, bbx2, bby2

def mixup_data(x, y, alpha=0.4, device='cpu'):
    """
    Applies MixUp augmentation to a batch of inputs and labels.
    x: tensor of images (B, C, H, W)
    y: tensor of target labels (B,)
    alpha: Beta distribution parameter
    Returns: mixed inputs, target pairs (y_a, y_b), and lambda
    """
    if alpha > 0:
        lam = np.random.beta(alpha, alpha)
    else:
        lam = 1.0

    batch_size = x.size(0)
    index = torch.randperm(batch_size).to(device)

    mixed_x = lam * x + (1 - lam) * x[index, :]
    y_a, y_b = y, y[index]
    return mixed_x, y_a, y_b, lam

def cutmix_data(x, y, alpha=1.0, device='cpu'):
    """
    Applies CutMix augmentation to a batch of inputs and labels.
    x: tensor of images (B, C, H, W)
    y: tensor of target labels (B,)
    alpha: Beta distribution parameter
    Returns: cutmix inputs, target pairs (y_a, y_b), and exact lambda
    """
    if alpha > 0:
        lam = np.random.beta(alpha, alpha)
    else:
        lam = 1.0

    batch_size = x.size(0)
    index = torch.randperm(batch_size).to(device)

    bbx1, bby1, bbx2, bby2 = rand_bbox(x.size(), lam)
    x_cutmix = x.clone()
    x_cutmix[:, :, bby1:bby2, bbx1:bbx2] = x[index, :, bby1:bby2, bbx1:bbx2]

    # Adjust lambda to match exact bounding box pixel ratio
    lam = 1 - ((bbx2 - bbx1) * (bby2 - bby1) / (x.size()[-1] * x.size()[-2]))
    y_a, y_b = y, y[index]
    return x_cutmix, y_a, y_b, lam

def mixup_cutmix_criterion(criterion, pred, y_a, y_b, lam):
    """
    Calculates weighted cross-entropy loss for MixUp or CutMix.
    loss = lam * loss(pred, y_a) + (1 - lam) * loss(pred, y_b)
    """
    return lam * criterion(pred, y_a) + (1 - lam) * criterion(pred, y_b)

def visualize_augmentations(sample_img_path: str, output_path: str):
    """
    Generates a demonstration figure visualizing all implemented augmentations.
    """
    img = Image.open(sample_img_path).convert('RGB')
    
    # Individual transforms
    t_crop = transforms.RandomResizedCrop(224, scale=(0.7, 0.9))
    t_flip = transforms.RandomHorizontalFlip(p=1.0)
    t_rot = transforms.RandomRotation(degrees=30)
    t_jitter = transforms.ColorJitter(brightness=0.5, contrast=0.5, saturation=0.5)
    t_affine = transforms.RandomAffine(degrees=15, translate=(0.15, 0.15), scale=(0.85, 1.15))
    
    # Prepare batch for Mixup and CutMix
    eval_t = transforms.Compose([transforms.Resize((224, 224)), transforms.ToTensor()])
    t1 = eval_t(img).unsqueeze(0)
    # Generate dummy secondary image (shifted)
    t2 = torch.roll(t1, shifts=60, dims=3)
    
    # Mixup
    mixed_t, _, _, lam_m = mixup_data(t1, torch.tensor([0]), alpha=0.5)
    # Cutmix
    cut_t, _, _, lam_c = cutmix_data(t1, torch.tensor([0]), alpha=1.0)
    
    fig, axes = plt.subplots(2, 4, figsize=(16, 8))
    
    demo_items = [
        ("Original (224x224)", transforms.Resize((224, 224))(img)),
        ("Random Resized Crop", t_crop(img)),
        ("Horizontal Flip", t_flip(img)),
        ("Random Rotation (30 deg)", t_rot(img)),
        ("Color Jitter (B/C/S)", t_jitter(img)),
        ("Random Affine", t_affine(img)),
        (f"MixUp (lambda={lam_m:.2f})", transforms.ToPILImage()(mixed_t.squeeze(0))),
        (f"CutMix (lambda={lam_c:.2f})", transforms.ToPILImage()(cut_t.squeeze(0)))
    ]
    
    for ax, (title, display_img) in zip(axes.flatten(), demo_items):
        ax.imshow(display_img)
        ax.set_title(title, fontsize=12, fontweight='bold')
        ax.axis('off')
        
    plt.suptitle("Comprehensive Data Augmentations (Spatial, Photometric, MixUp & CutMix)", 
                 fontsize=16, fontweight='bold', y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    plt.savefig(output_path, dpi=300)
    plt.close()
    print(f"[*] Augmentation demo saved to {output_path}")

if __name__ == "__main__":
    import sys
    test_img = sys.argv[1] if len(sys.argv) > 1 else "Waste_Classification_Project/dataset/garbage_classification/plastic/plastic1.jpg"
    out_demo = "Waste_Classification_Project/results/figures/augmentations_demo.png"
    visualize_augmentations(test_img, out_demo)
