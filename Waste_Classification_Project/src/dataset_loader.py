"""
PyTorch Dataset and DataLoader Module
Loads images from stratified split manifests, applies transforms,
and calculates class-imbalance weights for balanced cross-entropy training.
"""

import json
from pathlib import Path
from typing import Tuple, Optional
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from PIL import Image

import sys
from pathlib import Path

# Add project root and src directory to sys.path
_src_dir = Path(__file__).resolve().parent
_proj_root = _src_dir.parent
for p in [str(_src_dir), str(_proj_root)]:
    if p not in sys.path:
        sys.path.insert(0, p)

try:
    from src.augmentations import get_train_transforms, get_eval_transforms
except ImportError:
    from augmentations import get_train_transforms, get_eval_transforms

class WasteDataset(Dataset):
    """
    Custom PyTorch Dataset for Garbage Classification.
    Ensures safe RGB conversion and error handling.
    """
    def __init__(self, split_csv: str, transform=None):
        self.df = pd.read_csv(split_csv)
        self.transform = transform
        
        # Validate required columns
        required_cols = {'filepath', 'label_idx', 'class'}
        assert required_cols.issubset(self.df.columns), f"Split CSV must contain columns: {required_cols}"

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        row = self.df.iloc[idx]
        img_path = row['filepath']
        label = int(row['label_idx'])

        try:
            with Image.open(img_path) as img:
                img_rgb = img.convert('RGB')
        except Exception as e:
            raise RuntimeError(f"Error loading image at {img_path}: {e}")

        if self.transform is not None:
            image_tensor = self.transform(img_rgb)
        else:
            image_tensor = transforms.ToTensor()(img_rgb)

        return image_tensor, label

def compute_class_weights(train_csv: str, num_classes: int = 12) -> torch.Tensor:
    """
    Computes balanced class weights inversely proportional to class frequencies:
    weight[c] = total_samples / (num_classes * count[c])
    """
    df = pd.read_csv(train_csv)
    counts = df['label_idx'].value_counts().sort_index()
    total_samples = len(df)
    
    weights = []
    for c in range(num_classes):
        cnt = counts.get(c, 1)
        w = total_samples / (num_classes * cnt)
        weights.append(w)
        
    weights_tensor = torch.tensor(weights, dtype=torch.float32)
    # Normalize weights so mean is 1.0
    weights_tensor = weights_tensor / weights_tensor.mean()
    return weights_tensor

def get_dataloaders(
    project_root: str = "Waste_Classification_Project",
    batch_size: int = 32,
    num_workers: int = 0,
    image_size: int = 224
) -> Tuple[DataLoader, DataLoader, DataLoader, torch.Tensor, dict]:
    """
    Builds and returns training, validation, and test PyTorch DataLoaders,
    along with calculated class weights and documented label mapping.
    """
    root = Path(project_root)
    dataset_dir = root / "dataset"
    
    train_csv = str(dataset_dir / "train_split.csv")
    val_csv = str(dataset_dir / "val_split.csv")
    test_csv = str(dataset_dir / "test_split.csv")
    mapping_json = str(dataset_dir / "label_mapping.json")
    
    with open(mapping_json, 'r', encoding='utf-8') as f:
        label_mapping = json.load(f)
        
    num_classes = label_mapping['num_classes']
    class_weights = compute_class_weights(train_csv, num_classes=num_classes)
    
    train_dataset = WasteDataset(train_csv, transform=get_train_transforms(image_size))
    val_dataset = WasteDataset(val_csv, transform=get_eval_transforms(image_size))
    test_dataset = WasteDataset(test_csv, transform=get_eval_transforms(image_size))
    
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available()
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available()
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available()
    )
    
    print(f"[*] DataLoaders created: Train={len(train_dataset)}, Val={len(val_dataset)}, Test={len(test_dataset)}")
    print(f"[*] Class weights computed (min={class_weights.min():.2f}, max={class_weights.max():.2f})")
    
    return train_loader, val_loader, test_loader, class_weights, label_mapping

if __name__ == "__main__":
    train_l, val_l, test_l, weights, mapping = get_dataloaders()
    images, labels = next(iter(train_l))
    print(f"[*] Batch sample batch shape: images={images.shape}, labels={labels.shape}")
    print(f"[*] Class weights:\n{weights}")
