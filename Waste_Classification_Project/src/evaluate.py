"""
Evaluation and Comparison Module for Garbage Classification Models
Evaluates models on untouched test split:
- Accuracy, Precision (Macro/Weighted), Recall (Macro/Weighted), F1-Score (Macro/Weighted)
- Detailed per-class Classification Report
- Raw and Normalized Confusion Matrices with visual heatmaps
- Inference Latency (ms/sample) benchmarking
- Cross-model comparative analysis and champion selection
"""

import os
import sys
import time
import json
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    classification_report, confusion_matrix
)
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

_src_dir = Path(__file__).resolve().parent
_proj_root = _src_dir.parent
for p in [str(_src_dir), str(_proj_root)]:
    if p not in sys.path:
        sys.path.insert(0, p)

try:
    from src.models import build_model, count_parameters
    from src.dataset_loader import get_dataloaders
except ImportError:
    from models import build_model, count_parameters
    from dataset_loader import get_dataloaders

@torch.no_grad()
def evaluate_model_on_test(
    model_name: str,
    checkpoint_path: str,
    project_root: str = "Waste_Classification_Project",
    batch_size: int = 32,
    device: str = None,
    max_test_batches: int = None
) -> dict:
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(device)
    
    root = Path(project_root)
    figures_dir = root / "results" / "figures"
    metrics_dir = root / "results" / "metrics"
    figures_dir.mkdir(parents=True, exist_ok=True)
    metrics_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"[*] Loading test set for model: {model_name}...")
    _, _, test_loader, _, label_mapping = get_dataloaders(
        project_root=str(root),
        batch_size=batch_size,
        num_workers=0
    )
    num_classes = label_mapping['num_classes']
    classes = [label_mapping['idx_to_label'][str(i)] for i in range(num_classes)]
    
    # Instantiate model and load checkpoint
    is_custom = ("custom" in model_name.lower())
    model = build_model(model_name, num_classes=num_classes, pretrained=False).to(device)
    
    checkpoint = torch.load(checkpoint_path, map_location=device)
    if 'model_state_dict' in checkpoint:
        model.load_state_dict(checkpoint['model_state_dict'])
    else:
        model.load_state_dict(checkpoint)
    model.eval()
    print(f"[*] Loaded weights from: {checkpoint_path}")
    
    criterion = nn.CrossEntropyLoss()
    total_loss = 0.0
    all_preds = []
    all_targets = []
    all_probs = []
    
    # Inference benchmarking
    inference_start = time.time()
    
    for batch_idx, (images, labels) in enumerate(test_loader):
        if max_test_batches is not None and batch_idx >= max_test_batches:
            break
        images = images.to(device)
        labels = labels.to(device)
        
        outputs = model(images)
        loss = criterion(outputs, labels)
        
        probs = torch.softmax(outputs, dim=1)
        _, preds = torch.max(probs, dim=1)
        
        total_loss += loss.item() * images.size(0)
        all_preds.extend(preds.cpu().numpy())
        all_targets.extend(labels.cpu().numpy())
        all_probs.extend(probs.cpu().numpy())
        
    total_inference_time = time.time() - inference_start
    num_test_samples = len(all_targets)
    ms_per_sample = (total_inference_time / num_test_samples) * 1000.0
    
    test_loss = total_loss / num_test_samples
    accuracy = accuracy_score(all_targets, all_preds)
    
    macro_precision = precision_score(all_targets, all_preds, average='macro', zero_division=0)
    weighted_precision = precision_score(all_targets, all_preds, average='weighted', zero_division=0)
    
    macro_recall = recall_score(all_targets, all_preds, average='macro', zero_division=0)
    weighted_recall = recall_score(all_targets, all_preds, average='weighted', zero_division=0)
    
    macro_f1 = f1_score(all_targets, all_preds, average='macro', zero_division=0)
    weighted_f1 = f1_score(all_targets, all_preds, average='weighted', zero_division=0)
    
    # Per-class classification report
    report_dict = classification_report(
        all_targets, all_preds, 
        target_names=classes, 
        output_dict=True, 
        zero_division=0
    )
    report_text = classification_report(
        all_targets, all_preds, 
        target_names=classes, 
        zero_division=0
    )
    
    # Confusion Matrix
    cm_raw = confusion_matrix(all_targets, all_preds)
    cm_norm = cm_raw.astype('float') / cm_raw.sum(axis=1)[:, np.newaxis]
    
    # Plot Confusion Matrix (Raw and Normalized side by side)
    fig, axes = plt.subplots(1, 2, figsize=(20, 8))
    
    sns.heatmap(cm_raw, annot=True, fmt='d', cmap='Blues', 
                xticklabels=classes, yticklabels=classes, ax=axes[0])
    axes[0].set_title(f"{model_name.upper()} - Raw Confusion Matrix", fontsize=14, fontweight='bold')
    axes[0].set_xlabel("Predicted Class", fontsize=12)
    axes[0].set_ylabel("True Class", fontsize=12)
    axes[0].tick_params(axis='x', rotation=45)
    
    sns.heatmap(cm_norm, annot=True, fmt='.2f', cmap='Greens', 
                xticklabels=classes, yticklabels=classes, ax=axes[1])
    axes[1].set_title(f"{model_name.upper()} - Normalized Confusion Matrix (Recall)", fontsize=14, fontweight='bold')
    axes[1].set_xlabel("Predicted Class", fontsize=12)
    axes[1].set_ylabel("True Class", fontsize=12)
    axes[1].tick_params(axis='x', rotation=45)
    
    plt.tight_layout()
    cm_plot_path = figures_dir / f"{model_name}_confusion_matrix.png"
    plt.savefig(cm_plot_path, dpi=300)
    plt.close()
    print(f"[*] Confusion matrix heatmap saved to {cm_plot_path}")
    
    metrics = {
        "model_name": model_name,
        "checkpoint": checkpoint_path,
        "test_samples": num_test_samples,
        "test_loss": round(float(test_loss), 4),
        "accuracy": round(float(accuracy), 4),
        "macro_precision": round(float(macro_precision), 4),
        "weighted_precision": round(float(weighted_precision), 4),
        "macro_recall": round(float(macro_recall), 4),
        "weighted_recall": round(float(weighted_recall), 4),
        "macro_f1": round(float(macro_f1), 4),
        "weighted_f1": round(float(weighted_f1), 4),
        "total_inference_time_sec": round(float(total_inference_time), 3),
        "inference_latency_ms_per_image": round(float(ms_per_sample), 2),
        "classification_report": report_dict,
        "confusion_matrix_raw": cm_raw.tolist(),
        "confusion_matrix_norm": [[round(float(v), 4) for v in row] for row in cm_norm]
    }
    
    metrics_file = metrics_dir / f"{model_name}_test_metrics.json"
    with open(metrics_file, 'w', encoding='utf-8') as f:
        json.dump(metrics, f, indent=4)
    print(f"[*] Metrics saved to {metrics_file}")
    
    print(f"\n{'='*25} EVALUATION: {model_name.upper()} {'='*25}")
    print(f"  Test Loss       : {test_loss:.4f}")
    print(f"  Accuracy        : {accuracy*100:.2f}%")
    print(f"  Macro F1-Score  : {macro_f1:.4f}")
    print(f"  Weighted F1     : {weighted_f1:.4f}")
    print(f"  Macro Precision : {macro_precision:.4f}")
    print(f"  Macro Recall    : {macro_recall:.4f}")
    print(f"  Inference Speed : {ms_per_sample:.2f} ms / image")
    print(f"\nClassification Report:\n{report_text}")
    
    return metrics

def compare_all_models(project_root: str = "Waste_Classification_Project"):
    """
    Aggregates test metrics and training histories across all 3 models,
    generates side-by-side comparative charts, and selects the champion model.
    """
    root = Path(project_root)
    metrics_dir = root / "results" / "metrics"
    figures_dir = root / "results" / "figures"
    
    models = ["custom_cnn", "mobilenet_v2", "efficientnet_b0"]
    records = []
    
    for m in models:
        m_file = metrics_dir / f"{m}_test_metrics.json"
        h_file = metrics_dir / f"{m}_history.json"
        if m_file.exists():
            with open(m_file, 'r', encoding='utf-8') as f:
                data = json.load(f)
            train_time = 0.0
            if h_file.exists():
                with open(h_file, 'r', encoding='utf-8') as f:
                    h_data = json.load(f)
                    train_time = h_data.get('training_time_sec', 0.0)
            
            records.append({
                "Model": m.upper().replace("_", " "),
                "model_key": m,
                "Accuracy (%)": round(data['accuracy'] * 100, 2),
                "Macro F1": data['macro_f1'],
                "Weighted F1": data['weighted_f1'],
                "Macro Precision": data['macro_precision'],
                "Macro Recall": data['macro_recall'],
                "Inference Latency (ms)": data['inference_latency_ms_per_image'],
                "Training Time (s)": train_time
            })
            
    if not records:
        print("[!] No evaluation metrics found to compare.")
        return None
        
    df = pd.DataFrame(records)
    print("\n" + "="*40 + " MODEL BENCHMARK COMPARISON " + "="*40)
    print(df.to_string(index=False))
    
    # Save comparison table
    df.to_csv(metrics_dir / "model_comparison_table.csv", index=False)
    
    # Select champion model based on Macro F1 (penalizing bias toward majority classes)
    champion = df.loc[df['Macro F1'].idxmax()]
    print("\n" + "*"*60)
    print(f"[+] CHAMPION MODEL SELECTED: {champion['Model']}")
    print(f"    Reason: Highest Macro F1 ({champion['Macro F1']:.4f}) and balanced per-class discrimination.")
    print("*"*60 + "\n")
    
    # Comparative Visualizations
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    palette = sns.color_palette("muted", len(df))
    
    # 1. Accuracy vs Macro F1
    x = np.arange(len(df))
    width = 0.35
    axes[0, 0].bar(x - width/2, df['Accuracy (%)'], width, label='Accuracy (%)', color='royalblue')
    axes[0, 0].bar(x + width/2, df['Macro F1'] * 100, width, label='Macro F1 (%)', color='seagreen')
    axes[0, 0].set_title("Classification Accuracy vs Macro F1", fontsize=13, fontweight='bold')
    axes[0, 0].set_xticks(x)
    axes[0, 0].set_xticklabels(df['Model'], fontsize=11)
    axes[0, 0].set_ylabel("Percentage (%)", fontsize=11)
    axes[0, 0].legend()
    axes[0, 0].grid(axis='y', linestyle=':', alpha=0.6)
    
    # 2. Macro vs Weighted F1
    axes[0, 1].bar(x - width/2, df['Macro F1'], width, label='Macro F1', color='darkorange')
    axes[0, 1].bar(x + width/2, df['Weighted F1'], width, label='Weighted F1', color='purple')
    axes[0, 1].set_title("Macro F1 vs Weighted F1 (Imbalance Check)", fontsize=13, fontweight='bold')
    axes[0, 1].set_xticks(x)
    axes[0, 1].set_xticklabels(df['Model'], fontsize=11)
    axes[0, 1].set_ylabel("F1 Score", fontsize=11)
    axes[0, 1].legend()
    axes[0, 1].grid(axis='y', linestyle=':', alpha=0.6)
    
    # 3. Inference Latency
    bars3 = axes[1, 0].bar(df['Model'], df['Inference Latency (ms)'], color='crimson', width=0.5)
    axes[1, 0].set_title("Inference Latency (ms / sample)", fontsize=13, fontweight='bold')
    axes[1, 0].set_ylabel("Milliseconds", fontsize=11)
    axes[1, 0].grid(axis='y', linestyle=':', alpha=0.6)
    for b in bars3:
        axes[1, 0].annotate(f"{b.get_height():.1f} ms", (b.get_x() + b.get_width()/2., b.get_height() / 2),
                            ha='center', va='center', color='white', fontweight='bold')
                            
    # 4. Training Time
    bars4 = axes[1, 1].bar(df['Model'], df['Training Time (s)'], color='teal', width=0.5)
    axes[1, 1].set_title("Training Time (seconds)", fontsize=13, fontweight='bold')
    axes[1, 1].set_ylabel("Seconds", fontsize=11)
    axes[1, 1].grid(axis='y', linestyle=':', alpha=0.6)
    for b in bars4:
        axes[1, 1].annotate(f"{b.get_height():.1f} s", (b.get_x() + b.get_width()/2., b.get_height() / 2),
                            ha='center', va='center', color='white', fontweight='bold')
                            
    plt.suptitle("End-to-End Deep Learning Model Benchmark Comparison", fontsize=16, fontweight='bold', y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    comp_plot_path = figures_dir / "model_comparison.png"
    plt.savefig(comp_plot_path, dpi=300)
    plt.close()
    print(f"[*] Benchmark comparison plot saved to {comp_plot_path}")
    
    comp_summary = {
        "models_evaluated": records,
        "champion_model": champion.to_dict()
    }
    with open(metrics_dir / "model_comparison.json", 'w', encoding='utf-8') as f:
        json.dump(comp_summary, f, indent=4)
        
    return comp_summary

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate Garbage Classification Models")
    parser.add_argument("--model", type=str, default="all", choices=["custom_cnn", "mobilenet_v2", "efficientnet_b0", "all"])
    parser.add_argument("--checkpoint", type=str, default=None)
    parser.add_argument("--project_root", type=str, default="Waste_Classification_Project")
    parser.add_argument("--batch_size", type=int, default=32)
    
    args = parser.parse_args()
    
    if args.model == "all":
        compare_all_models(args.project_root)
    else:
        chk = args.checkpoint or f"{args.project_root}/saved_models/{args.model}_best.pth"
        evaluate_model_on_test(args.model, chk, args.project_root, args.batch_size)
