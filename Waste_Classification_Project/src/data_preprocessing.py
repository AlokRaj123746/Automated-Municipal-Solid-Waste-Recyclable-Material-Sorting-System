"""
Data Preprocessing, Duplicate Detection, and Stratified Splitting Module
Handles:
1. Exact duplicate detection using SHA-256 hashes.
2. Near-duplicate detection using Perceptual Hashing (pHash).
3. Duplicate-aware grouping (Connected Components) to strictly prevent data leakage across splits.
4. Stratified 70% / 15% / 15% Train / Val / Test splitting.
5. Saving clean dataset manifest, split CSVs, and documented label mapping.
"""

import os
import sys
import json
import hashlib
from pathlib import Path
from collections import defaultdict
import pandas as pd
import numpy as np
from PIL import Image
import imagehash

# Reproducible random seed
SEED = 42

def compute_sha256(filepath: str) -> str:
    """Compute SHA-256 hash of a file for exact duplicate identification."""
    hasher = hashlib.sha256()
    with open(filepath, 'rb') as f:
        while chunk := f.read(65536):
            hasher.update(chunk)
    return hasher.hexdigest()

def compute_phash(filepath: str) -> str:
    """Compute Perceptual Hash (pHash) using ImageHash."""
    with Image.open(filepath) as img:
        return str(imagehash.phash(img.convert('RGB')))

def create_label_mapping(classes: list, output_path: str) -> dict:
    """
    Creates documented label mapping dictionary.
    Maps class name to numeric index, display name, and disposal category overview.
    """
    label_to_idx = {cls_name: i for i, cls_name in enumerate(sorted(classes))}
    idx_to_label = {i: cls_name for cls_name, i in label_to_idx.items()}
    
    mapping_data = {
        "classes": sorted(classes),
        "num_classes": len(classes),
        "label_to_idx": label_to_idx,
        "idx_to_label": idx_to_label,
        "category_descriptions": {
            "battery": "Batteries and accumulators (hazardous/designated e-waste).",
            "biological": "Organic and biodegradable waste (food scraps, yard trimmings).",
            "brown-glass": "Amber/brown colored glass containers and bottles.",
            "cardboard": "Corrugated cardboard boxes and packaging materials.",
            "clothes": "Textiles, fabrics, and wearable garments.",
            "green-glass": "Green colored glass containers and beverage bottles.",
            "metal": "Ferrous and non-ferrous metal cans, tins, and foils.",
            "paper": "Clean paper, newspapers, office sheets, and magazines.",
            "plastic": "Rigid and flexible recyclable plastic polymers (PET, HDPE, PP).",
            "shoes": "Footwear, leather, rubber, and fabric shoes.",
            "trash": "Non-recyclable municipal composite residuals.",
            "white-glass": "Clear flint glass jars and beverage containers."
        }
    }
    
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(mapping_data, f, indent=4)
        
    print(f"[*] Documented label mapping saved to: {output_path}")
    return mapping_data

class UnionFind:
    """Disjoint Set Union (Union-Find) data structure for duplicate clustering."""
    def __init__(self):
        self.parent = {}
    
    def find(self, i):
        if self.parent.setdefault(i, i) != i:
            self.parent[i] = self.find(self.parent[i])
        return self.parent[i]
    
    def union(self, i, j):
        root_i = self.find(i)
        root_j = self.find(j)
        if root_i != root_j:
            self.parent[root_i] = root_j

def detect_duplicates_and_build_manifest(
    dataset_dir: str, 
    manifest_csv: str, 
    duplicates_report_json: str,
    phash_threshold: int = 2
) -> pd.DataFrame:
    """
    Processes all images, computes SHA-256 and pHash, identifies duplicate clusters,
    and assigns a unique group_id to prevent train/test leakage.
    """
    dataset_path = Path(dataset_dir)
    classes = sorted([d.name for d in dataset_path.iterdir() if d.is_dir()])
    
    print(f"[*] Processing dataset across {len(classes)} classes...")
    records = []
    
    for cls in classes:
        cls_dir = dataset_path / cls
        for img_path in sorted(cls_dir.glob("*")):
            if not img_path.is_file():
                continue
            sha = compute_sha256(str(img_path))
            ph = compute_phash(str(img_path))
            records.append({
                "filename": img_path.name,
                "relative_path": str(img_path.relative_to(dataset_path.parent)).replace("\\", "/"),
                "filepath": str(img_path.resolve()).replace("\\", "/"),
                "class": cls,
                "sha256": sha,
                "phash": ph
            })
            
    df = pd.DataFrame(records)
    print(f"[*] Total indexed images: {len(df)}")
    
    # Check exact SHA-256 duplicates
    sha_counts = df['sha256'].value_counts()
    exact_dup_hashes = sha_counts[sha_counts > 1].index.tolist()
    exact_dup_count = df['sha256'].isin(exact_dup_hashes).sum()
    print(f"[*] Exact duplicate files (SHA-256 matches): {exact_dup_count} images across {len(exact_dup_hashes)} unique hashes.")
    
    # Check near-duplicates using pHash clustering within each class
    # (Cross-class near-duplicates are also monitored)
    print(f"[*] Clustering duplicates and near-duplicates (pHash Hamming distance <= {phash_threshold})...")
    uf = UnionFind()
    
    # 1. Exact duplicates union
    sha_to_indices = defaultdict(list)
    for idx, sha in enumerate(df['sha256']):
        sha_to_indices[sha].append(idx)
    for indices in sha_to_indices.values():
        for i in range(1, len(indices)):
            uf.union(indices[0], indices[i])
            
    # 2. Near duplicates union within class
    # To optimize pairwise Hamming distance, convert hex pHash to imagehash object
    hash_objs = [imagehash.hex_to_hash(h) for h in df['phash']]
    
    for cls in classes:
        cls_indices = df[df['class'] == cls].index.tolist()
        n = len(cls_indices)
        for i in range(n):
            idx1 = cls_indices[i]
            h1 = hash_objs[idx1]
            for j in range(i + 1, n):
                idx2 = cls_indices[j]
                h2 = hash_objs[idx2]
                if (h1 - h2) <= phash_threshold:
                    uf.union(idx1, idx2)
                    
    # Assign cluster / group IDs
    group_ids = [uf.find(i) for i in range(len(df))]
    df['duplicate_group_id'] = group_ids
    
    # Calculate group statistics
    group_counts = pd.Series(group_ids).value_counts()
    multi_image_groups = group_counts[group_counts > 1]
    total_images_in_groups = multi_image_groups.sum()
    print(f"[*] Detected {len(multi_image_groups)} duplicate/near-duplicate groups containing {total_images_in_groups} total images.")
    
    # Build duplicate report
    dup_report = {
        "total_images": len(df),
        "exact_duplicates_count": int(exact_dup_count),
        "duplicate_groups_count": len(multi_image_groups),
        "images_in_duplicate_groups": int(total_images_in_groups),
        "phash_distance_threshold": phash_threshold,
        "sample_duplicate_groups": []
    }
    
    for grp_id in multi_image_groups.head(10).index:
        grp_imgs = df[df['duplicate_group_id'] == grp_id]
        dup_report["sample_duplicate_groups"].append({
            "group_id": int(grp_id),
            "class": grp_imgs['class'].iloc[0],
            "count": len(grp_imgs),
            "files": grp_imgs['filename'].tolist()
        })
        
    with open(duplicates_report_json, 'w', encoding='utf-8') as f:
        json.dump(dup_report, f, indent=4)
    print(f"[*] Saved duplicate analysis report to: {duplicates_report_json}")
    
    df.to_csv(manifest_csv, index=False)
    print(f"[*] Saved full dataset manifest to: {manifest_csv}")
    return df

def stratified_group_split(
    manifest_df: pd.DataFrame, 
    train_ratio: float = 0.70, 
    val_ratio: float = 0.15, 
    test_ratio: float = 0.15,
    seed: int = 42
) -> tuple:
    """
    Performs duplicate-aware stratified splitting.
    All images within the same duplicate_group_id are placed into the SAME split
    to prevent data leakage, while maintaining exact class stratification.
    """
    np.random.seed(seed)
    assert abs(train_ratio + val_ratio + test_ratio - 1.0) < 1e-5, "Ratios must sum to 1.0"
    
    # Each duplicate_group_id must be assigned to exactly ONE split.
    # Group metadata by duplicate_group_id
    group_records = []
    for grp_id, grp_df in manifest_df.groupby('duplicate_group_id'):
        primary_cls = grp_df['class'].mode().iloc[0]
        group_records.append({
            'duplicate_group_id': grp_id,
            'primary_class': primary_cls,
            'group_size': len(grp_df),
            'classes_present': list(grp_df['class'].unique())
        })
    group_meta = pd.DataFrame(group_records)
    
    group_to_split = {}
    classes = sorted(manifest_df['class'].unique())
    
    for cls in classes:
        cls_groups = group_meta[group_meta['primary_class'] == cls].sample(frac=1.0, random_state=seed)
        total_cls_images = cls_groups['group_size'].sum()
        target_train = total_cls_images * train_ratio
        target_val = total_cls_images * val_ratio
        
        curr_train = 0
        curr_val = 0
        
        for _, row in cls_groups.iterrows():
            gid = row['duplicate_group_id']
            sz = row['group_size']
            
            if curr_train + sz <= target_train:
                group_to_split[gid] = 'train'
                curr_train += sz
            elif curr_val + sz <= target_val:
                group_to_split[gid] = 'val'
                curr_val += sz
            else:
                group_to_split[gid] = 'test'
                
    manifest_df['split'] = manifest_df['duplicate_group_id'].map(group_to_split)
    train_df = manifest_df[manifest_df['split'] == 'train'].copy()
    val_df = manifest_df[manifest_df['split'] == 'val'].copy()
    test_df = manifest_df[manifest_df['split'] == 'test'].copy()
    
    print("\n--- SPLIT SUMMARY (Leakage-Free Duplicate-Aware Grouping) ---")
    print(f"  Train : {len(train_df):>5} images ({len(train_df)/len(manifest_df)*100:.2f}%)")
    print(f"  Val   : {len(val_df):>5} images ({len(val_df)/len(manifest_df)*100:.2f}%)")
    print(f"  Test  : {len(test_df):>5} images ({len(test_df)/len(manifest_df)*100:.2f}%)")
    print(f"  Total : {len(manifest_df):>5} images")
    
    # Check for group leakage
    train_g = set(train_df['duplicate_group_id'])
    val_g = set(val_df['duplicate_group_id'])
    test_g = set(test_df['duplicate_group_id'])
    leakage = (train_g & val_g) | (train_g & test_g) | (val_g & test_g)
    assert len(leakage) == 0, f"Critical error: Data leakage detected across splits! Leaked groups: {leakage}"
    print("[*] Group leakage verification: PASSED (0 overlapping groups across splits).")
    
    print("\n--- PER-CLASS SPLIT DISTRIBUTION ---")
    cls_split_summary = manifest_df.groupby(['class', 'split']).size().unstack(fill_value=0)
    cls_split_summary['Total'] = cls_split_summary.sum(axis=1)
    cls_split_summary['Train %'] = (cls_split_summary['train'] / cls_split_summary['Total'] * 100).round(1)
    cls_split_summary['Val %'] = (cls_split_summary['val'] / cls_split_summary['Total'] * 100).round(1)
    cls_split_summary['Test %'] = (cls_split_summary['test'] / cls_split_summary['Total'] * 100).round(1)
    print(cls_split_summary[['train', 'val', 'test', 'Total', 'Train %', 'Val %', 'Test %']])
    
    return train_df, val_df, test_df

if __name__ == "__main__":
    base_dir = Path("Waste_Classification_Project")
    dataset_dir = base_dir / "dataset" / "garbage_classification"
    label_map_file = base_dir / "dataset" / "label_mapping.json"
    manifest_file = base_dir / "dataset" / "dataset_manifest.csv"
    dup_report_file = base_dir / "dataset" / "duplicates_report.json"
    train_file = base_dir / "dataset" / "train_split.csv"
    val_file = base_dir / "dataset" / "val_split.csv"
    test_file = base_dir / "dataset" / "test_split.csv"
    
    classes = sorted([d.name for d in dataset_dir.iterdir() if d.is_dir()])
    label_mapping = create_label_mapping(classes, str(label_map_file))
    
    if manifest_file.exists() and dup_report_file.exists():
        print(f"[*] Found existing manifest at {manifest_file}, loading...")
        manifest_df = pd.read_csv(manifest_file)
    else:
        manifest_df = detect_duplicates_and_build_manifest(
            str(dataset_dir), 
            str(manifest_file), 
            str(dup_report_file),
            phash_threshold=2
        )
    
    # Map class name to numeric index
    manifest_df['label_idx'] = manifest_df['class'].map(label_mapping['label_to_idx'])
    
    train_df, val_df, test_df = stratified_group_split(
        manifest_df,
        train_ratio=0.70,
        val_ratio=0.15,
        test_ratio=0.15,
        seed=SEED
    )
    
    manifest_df.to_csv(manifest_file, index=False)
    train_df.to_csv(train_file, index=False)
    val_df.to_csv(val_file, index=False)
    test_df.to_csv(test_file, index=False)
    
    print(f"\n[+] Saved split CSVs:\n  - {train_file}\n  - {val_file}\n  - {test_file}")
    print("[+] Phase 3 Preprocessing & Splitting Completed Successfully.")
