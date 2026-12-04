"""
Training Pipeline for Garbage Classification Models
Supports:
- Custom CNN, MobileNetV2, EfficientNet-B0
- Standard and Class-Weighted Cross-Entropy Loss
- MixUp and CutMix Augmentations with soft-label loss
- AdamW Optimizer and Cosine Annealing Learning Rate Scheduling
- Early Stopping and Best Checkpoint Serialization
- Training History Tracking (Loss, Accuracy per Epoch)
- GPU/CPU Automatic Device Selection and Reproducibility
"""

import os
import sys
import time
import json
import argparse
import random
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

_src_dir = Path(__file__).resolve().parent
_proj_root = _src_dir.parent
for p in [str(_src_dir), str(_proj_root)]:
    if p not in sys.path:
        sys.path.insert(0, p)

try:
    from src.models import build_model, count_parameters
    from src.dataset_loader import get_dataloaders
    from src.augmentations import mixup_data, cutmix_data, mixup_cutmix_criterion
except ImportError:
    from models import build_model, count_parameters
    from dataset_loader import get_dataloaders
    from augmentations import mixup_data, cutmix_data, mixup_cutmix_criterion

def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

def train_one_epoch(
    model: nn.Module,
    dataloader,
    criterion,
    optimizer,
    device,
    use_mixup_cutmix: bool = False,
    mixup_alpha: float = 0.4,
    cutmix_alpha: float = 1.0,
    mixup_prob: float = 0.5,
    max_batches: int = None
) -> tuple:
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    for batch_idx, (images, labels) in enumerate(dataloader):
        if max_batches is not None and batch_idx >= max_batches:
            break
            
        images = images.to(device)
        labels = labels.to(device)
        optimizer.zero_grad()

        # Apply Mixup or Cutmix if enabled
        if use_mixup_cutmix and random.random() < mixup_prob:
            use_cutmix = random.random() < 0.5
            if use_cutmix:
                mixed_images, y_a, y_b, lam = cutmix_data(images, labels, alpha=cutmix_alpha, device=device)
            else:
                mixed_images, y_a, y_b, lam = mixup_data(images, labels, alpha=mixup_alpha, device=device)
            
            outputs = model(mixed_images)
            loss = mixup_cutmix_criterion(criterion, outputs, y_a, y_b, lam)
            
            # Approximate accuracy for mixed batches: prediction matches majority label
            _, preds = torch.max(outputs, 1)
            primary_labels = y_a if lam >= 0.5 else y_b
            correct += (preds == primary_labels).sum().item()
        else:
            outputs = model(images)
            loss = criterion(outputs, labels)
            _, preds = torch.max(outputs, 1)
            correct += (preds == labels).sum().item()

        loss.backward()
        # Gradient clipping for numerical stability
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
        optimizer.step()

        running_loss += loss.item() * images.size(0)
        total += labels.size(0)

    epoch_loss = running_loss / max(1, total)
    epoch_acc = correct / max(1, total)
    return epoch_loss, epoch_acc

@torch.no_grad()
def evaluate_epoch(model: nn.Module, dataloader, criterion, device, max_batches: int = None) -> tuple:
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0

    for batch_idx, (images, labels) in enumerate(dataloader):
        if max_batches is not None and batch_idx >= max_batches:
            break
            
        images = images.to(device)
        labels = labels.to(device)

        outputs = model(images)
        loss = criterion(outputs, labels)

        _, preds = torch.max(outputs, 1)
        running_loss += loss.item() * images.size(0)
        correct += (preds == labels).sum().item()
        total += labels.size(0)

    epoch_loss = running_loss / max(1, total)
    epoch_acc = correct / max(1, total)
    return epoch_loss, epoch_acc

def plot_training_history(history: dict, model_name: str, output_path: str):
    epochs = range(1, len(history['train_loss']) + 1)
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Loss plot
    axes[0].plot(epochs, history['train_loss'], 'o-', label='Train Loss', color='royalblue', linewidth=2)
    axes[0].plot(epochs, history['val_loss'], 's--', label='Val Loss', color='crimson', linewidth=2)
    axes[0].set_title(f"{model_name.upper()} - Cross-Entropy Loss", fontsize=14, fontweight='bold')
    axes[0].set_xlabel("Epoch", fontsize=12)
    axes[0].set_ylabel("Loss", fontsize=12)
    axes[0].legend(fontsize=11)
    axes[0].grid(True, linestyle=':', alpha=0.6)
    
    # Accuracy plot
    axes[1].plot(epochs, [a * 100 for a in history['train_acc']], 'o-', label='Train Acc', color='royalblue', linewidth=2)
    axes[1].plot(epochs, [a * 100 for a in history['val_acc']], 's--', label='Val Acc', color='crimson', linewidth=2)
    axes[1].set_title(f"{model_name.upper()} - Classification Accuracy (%)", fontsize=14, fontweight='bold')
    axes[1].set_xlabel("Epoch", fontsize=12)
    axes[1].set_ylabel("Accuracy (%)", fontsize=12)
    axes[1].legend(fontsize=11)
    axes[1].grid(True, linestyle=':', alpha=0.6)
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()
    print(f"[*] Training curves saved to {output_path}")

def run_training(args):
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[*] Execution device: {device}")
    
    project_root = Path(args.project_root)
    save_dir = project_root / "saved_models"
    results_dir = project_root / "results"
    figures_dir = results_dir / "figures"
    metrics_dir = results_dir / "metrics"
    
    for d in [save_dir, results_dir, figures_dir, metrics_dir]:
        d.mkdir(parents=True, exist_ok=True)
        
    print(f"[*] Loading datasets with batch_size={args.batch_size}...")
    train_loader, val_loader, test_loader, class_weights, label_mapping = get_dataloaders(
        project_root=str(project_root),
        batch_size=args.batch_size,
        num_workers=args.num_workers
    )
    
    num_classes = label_mapping['num_classes']
    print(f"[*] Initializing model: {args.model} (num_classes={num_classes})...")
    
    is_custom = ("custom" in args.model.lower())
    model = build_model(
        model_name=args.model,
        num_classes=num_classes,
        pretrained=(not is_custom) and args.pretrained,
        freeze_backbone=args.freeze_backbone
    ).to(device)
    
    params = count_parameters(model)
    print(f"[*] Parameters: Total={params['total']:,}, Trainable={params['trainable']:,}")
    
    # Loss function: Class-weighted or standard CrossEntropy
    if args.use_class_weights:
        weights = class_weights.to(device)
        criterion = nn.CrossEntropyLoss(weight=weights)
        print("[*] Using Class-Weighted Cross-Entropy Loss to address class imbalance.")
    else:
        criterion = nn.CrossEntropyLoss()
        print("[*] Using standard Cross-Entropy Loss.")
        
    # Optimizer and Scheduler
    optimizer = AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=args.lr,
        weight_decay=args.weight_decay
    )
    scheduler = CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=args.lr * 0.05)
    
    best_val_loss = float('inf')
    best_val_acc = 0.0
    patience_counter = 0
    best_checkpoint_path = save_dir / f"{args.model}_best.pth"
    
    history = {
        'model_name': args.model,
        'train_loss': [],
        'train_acc': [],
        'val_loss': [],
        'val_acc': [],
        'epochs': args.epochs,
        'batch_size': args.batch_size,
        'learning_rate': args.lr,
        'total_params': params['total'],
        'trainable_params': params['trainable'],
        'training_time_sec': 0.0
    }
    
    print(f"\n{'='*20} START TRAINING: {args.model.upper()} ({args.epochs} Epochs) {'='*20}")
    start_time = time.time()
    
    for epoch in range(1, args.epochs + 1):
        epoch_start = time.time()
        
        train_loss, train_acc = train_one_epoch(
            model=model,
            dataloader=train_loader,
            criterion=criterion,
            optimizer=optimizer,
            device=device,
            use_mixup_cutmix=args.use_mixup_cutmix,
            mixup_prob=args.mixup_prob,
            max_batches=args.max_batches_per_epoch
        )
        
        val_loss, val_acc = evaluate_epoch(
            model=model,
            dataloader=val_loader,
            criterion=criterion,
            device=device,
            max_batches=args.max_batches_per_epoch
        )
        
        scheduler.step()
        epoch_time = time.time() - epoch_start
        current_lr = optimizer.param_groups[0]['lr']
        
        history['train_loss'].append(round(train_loss, 4))
        history['train_acc'].append(round(train_acc, 4))
        history['val_loss'].append(round(val_loss, 4))
        history['val_acc'].append(round(val_acc, 4))
        
        print(f"Epoch [{epoch:02d}/{args.epochs:02d}] ({epoch_time:.1f}s) - "
              f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc*100:.2f}% | "
              f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc*100:.2f}% | "
              f"LR: {current_lr:.6f}")
        
        # Checkpoint saving on best validation loss
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_val_acc = val_acc
            patience_counter = 0
            
            torch.save({
                'epoch': epoch,
                'model_name': args.model,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_loss': val_loss,
                'val_acc': val_acc,
                'label_mapping': label_mapping,
                'num_classes': num_classes
            }, best_checkpoint_path)
            print(f"  --> Checkpoint saved (New Best Val Loss: {val_loss:.4f}, Acc: {val_acc*100:.2f}%)")
        else:
            patience_counter += 1
            if patience_counter >= args.patience:
                print(f"[*] Early stopping triggered after {patience_counter} epochs without improvement.")
                break
                
    total_training_time = time.time() - start_time
    history['training_time_sec'] = round(total_training_time, 2)
    history['best_val_loss'] = round(best_val_loss, 4)
    history['best_val_acc'] = round(best_val_acc, 4)
    print(f"\n[*] Training completed in {total_training_time:.1f}s (~{total_training_time/60:.2f} mins).")
    print(f"[*] Best Validation Accuracy: {best_val_acc*100:.2f}%, Best Val Loss: {best_val_loss:.4f}")
    
    # Save history json and curve plots
    history_file = metrics_dir / f"{args.model}_history.json"
    with open(history_file, 'w', encoding='utf-8') as f:
        json.dump(history, f, indent=4)
        
    curve_plot_file = figures_dir / f"{args.model}_training_curves.png"
    plot_training_history(history, args.model, str(curve_plot_file))
    
    return history

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train Garbage Classification Model")
    parser.add_argument("--model", type=str, default="custom_cnn", choices=["custom_cnn", "mobilenet_v2", "efficientnet_b0"])
    parser.add_argument("--epochs", type=int, default=5, help="Number of training epochs")
    parser.add_argument("--max_batches_per_epoch", type=int, default=None, help="Optional batch limit per epoch for rapid testing or CPU fallback")
    parser.add_argument("--batch_size", type=int, default=32, help="Mini-batch size")
    parser.add_argument("--lr", type=float, default=1e-3, help="Initial learning rate")
    parser.add_argument("--weight_decay", type=float, default=1e-2, help="L2 regularization")
    parser.add_argument("--use_class_weights", action="store_true", default=True, help="Use class-weighted loss")
    parser.add_argument("--use_mixup_cutmix", action="store_true", default=True, help="Enable MixUp and CutMix")
    parser.add_argument("--mixup_prob", type=float, default=0.5, help="Probability of applying MixUp/CutMix")
    parser.add_argument("--freeze_backbone", action="store_true", default=False, help="Freeze backbone for transfer learning")
    parser.add_argument("--pretrained", action="store_true", default=True, help="Load ImageNet pretrained weights")
    parser.add_argument("--patience", type=int, default=3, help="Early stopping patience")
    parser.add_argument("--num_workers", type=int, default=0, help="PyTorch dataloader workers")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--project_root", type=str, default="Waste_Classification_Project")
    
    args = parser.parse_args()
    run_training(args)
