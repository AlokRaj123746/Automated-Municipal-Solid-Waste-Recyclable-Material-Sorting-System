"""
Exploratory Data Analysis (EDA) Script for Garbage Classification Dataset
Inspects directory structure, formats, dimensions, counts, class imbalance, and corrupted images.
Generates comprehensive figures and summary statistics.
"""

import os
import sys
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')  # Headless backend
import matplotlib.pyplot as plt
import seaborn as sns
from PIL import Image

# Set random seed
np.random.seed(42)

def run_eda(dataset_dir: str, output_fig_dir: str, output_csv_path: str):
    dataset_path = Path(dataset_dir)
    fig_path = Path(output_fig_dir)
    fig_path.mkdir(parents=True, exist_ok=True)
    
    print(f"[*] Starting EDA on dataset located at: {dataset_path}")
    
    classes = sorted([d.name for d in dataset_path.iterdir() if d.is_dir()])
    print(f"[*] Identified {len(classes)} classes: {classes}")
    
    records = []
    corrupted_images = []
    
    for cls in classes:
        cls_dir = dataset_path / cls
        for img_file in cls_dir.glob("*"):
            if not img_file.is_file():
                continue
            
            file_size_kb = img_file.stat().st_size / 1024.0
            
            # Check readability and retrieve image attributes
            try:
                with Image.open(img_file) as img:
                    img.verify()
                # Re-open for mode and size (verify closes or invalidates some attributes)
                with Image.open(img_file) as img:
                    width, height = img.size
                    mode = img.mode
                    format_name = img.format
                
                records.append({
                    "filepath": str(img_file.resolve()),
                    "filename": img_file.name,
                    "class": cls,
                    "format": format_name,
                    "mode": mode,
                    "width": width,
                    "height": height,
                    "aspect_ratio": round(width / height, 3),
                    "size_kb": round(file_size_kb, 2),
                    "is_corrupted": False
                })
            except Exception as e:
                print(f"[!] Warning: Corrupted image detected: {img_file} - Reason: {e}")
                corrupted_images.append(str(img_file))
                records.append({
                    "filepath": str(img_file.resolve()),
                    "filename": img_file.name,
                    "class": cls,
                    "format": None,
                    "mode": None,
                    "width": None,
                    "height": None,
                    "aspect_ratio": None,
                    "size_kb": round(file_size_kb, 2),
                    "is_corrupted": True
                })
                
    df = pd.DataFrame(records)
    df.to_csv(output_csv_path, index=False)
    print(f"[*] Saved image metadata to {output_csv_path} (Total images: {len(df)})")
    print(f"[*] Corrupted / Unreadable images count: {len(corrupted_images)}")
    
    # Class Distribution Analysis
    class_counts = df['class'].value_counts()[classes]
    class_percentages = (class_counts / len(df)) * 100
    
    print("\n--- CLASS DISTRIBUTION ---")
    for cls in classes:
        print(f"  {cls:<15}: {class_counts[cls]:>5} images ({class_percentages[cls]:>5.2f}%)")
    
    # Class Imbalance Ratio
    max_count = class_counts.max()
    min_count = class_counts.min()
    imbalance_ratio = max_count / min_count
    print(f"\n[*] Most frequent class: {class_counts.idxmax()} ({max_count})")
    print(f"[*] Least frequent class: {class_counts.idxmin()} ({min_count})")
    print(f"[*] Class imbalance ratio (Max/Min): {imbalance_ratio:.2f}")
    
    # Dimension Statistics
    valid_df = df[~df['is_corrupted']]
    print("\n--- DIMENSION SUMMARY ---")
    print(f"  Widths : Min={valid_df['width'].min()}, Max={valid_df['width'].max()}, Median={valid_df['width'].median()}, Mean={valid_df['width'].mean():.1f}")
    print(f"  Heights: Min={valid_df['height'].min()}, Max={valid_df['height'].max()}, Median={valid_df['height'].median()}, Mean={valid_df['height'].mean():.1f}")
    print(f"  Modes  : {dict(valid_df['mode'].value_counts())}")
    print(f"  Formats: {dict(valid_df['format'].value_counts())}")
    
    # 1. Visualization: Class Distribution Bar Plot
    plt.figure(figsize=(14, 6))
    palette = sns.color_palette("viridis", len(classes))
    ax = sns.barplot(x=class_counts.index, y=class_counts.values, palette=palette)
    plt.title("Municipal Solid Waste Class Distribution (12 Categories)", fontsize=16, fontweight='bold', pad=15)
    plt.xlabel("Waste Category", fontsize=12, fontweight='bold')
    plt.ylabel("Number of Images", fontsize=12, fontweight='bold')
    plt.xticks(rotation=45, ha='right', fontsize=11)
    
    for i, p in enumerate(ax.patches):
        count = int(p.get_height())
        pct = class_percentages.iloc[i]
        ax.annotate(f"{count}\n({pct:.1f}%)", 
                    (p.get_x() + p.get_width() / 2., p.get_height() / 2),
                    ha='center', va='center', fontsize=9, color='white', fontweight='bold')
    plt.tight_layout()
    dist_plot_path = fig_path / "class_distribution.png"
    plt.savefig(dist_plot_path, dpi=300)
    plt.close()
    print(f"[*] Saved class distribution chart to {dist_plot_path}")
    
    # 2. Visualization: Dimensions Distribution
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    sns.histplot(valid_df['width'], bins=30, ax=axes[0], color='teal', kde=True)
    axes[0].set_title("Image Width Distribution", fontsize=14, fontweight='bold')
    axes[0].set_xlabel("Width (pixels)")
    axes[0].set_ylabel("Count")
    
    sns.histplot(valid_df['height'], bins=30, ax=axes[1], color='coral', kde=True)
    axes[1].set_title("Image Height Distribution", fontsize=14, fontweight='bold')
    axes[1].set_xlabel("Height (pixels)")
    axes[1].set_ylabel("Count")
    plt.tight_layout()
    dim_plot_path = fig_path / "dimensions_distribution.png"
    plt.savefig(dim_plot_path, dpi=300)
    plt.close()
    print(f"[*] Saved dimensions distribution chart to {dim_plot_path}")
    
    # 3. Visualization: Sample Grid of All 12 Classes
    fig, axes = plt.subplots(3, 4, figsize=(16, 12))
    axes = axes.flatten()
    
    for idx, cls in enumerate(classes):
        cls_df = valid_df[valid_df['class'] == cls]
        sample_row = cls_df.sample(n=1, random_state=42).iloc[0]
        sample_img = Image.open(sample_row['filepath']).convert("RGB")
        
        axes[idx].imshow(sample_img)
        axes[idx].set_title(f"Class: {cls}\nSize: {sample_row['width']}x{sample_row['height']}", 
                            fontsize=12, fontweight='bold')
        axes[idx].axis("off")
        
    plt.suptitle("Garbage Classification Dataset - Sample Images from 12 Classes", 
                 fontsize=18, fontweight='bold', y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    sample_grid_path = fig_path / "sample_grid.png"
    plt.savefig(sample_grid_path, dpi=300)
    plt.close()
    print(f"[*] Saved sample grid chart to {sample_grid_path}")
    
    print("\n[+] Phase 2 EDA Completed Successfully.")

if __name__ == "__main__":
    dataset_directory = sys.argv[1] if len(sys.argv) > 1 else "Waste_Classification_Project/dataset/garbage_classification"
    figures_directory = sys.argv[2] if len(sys.argv) > 2 else "Waste_Classification_Project/results/figures"
    metadata_csv = sys.argv[3] if len(sys.argv) > 3 else "Waste_Classification_Project/dataset/eda_metadata.csv"
    run_eda(dataset_directory, figures_directory, metadata_csv)
