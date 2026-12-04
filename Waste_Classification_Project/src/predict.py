"""
Inference Module for Garbage Classification System
Loads trained checkpoints, performs preprocessing, computes class probabilities,
and formats comprehensive prediction and disposal outputs.
"""

import os
import sys
import json
from pathlib import Path
from typing import Dict, Any, Union
from PIL import Image
import torch
import torchvision.transforms as transforms

# Bootstrap sys.path
_src_dir = Path(__file__).resolve().parent
_proj_root = _src_dir.parent
for p in [str(_src_dir), str(_proj_root)]:
    if p not in sys.path:
        sys.path.insert(0, p)

try:
    from src.models import build_model
    from src.augmentations import get_eval_transforms
    from src.recommendations import get_disposal_recommendation
except ImportError:
    from models import build_model
    from augmentations import get_eval_transforms
    from recommendations import get_disposal_recommendation

class WastePredictor:
    """
    Inference engine managing loaded PyTorch model checkpoints.
    Supports on-the-fly switching between Custom CNN, MobileNetV2, and EfficientNet-B0.
    """
    def __init__(
        self,
        model_name: str = "efficientnet_b0",
        checkpoint_path: str = None,
        project_root: str = "Waste_Classification_Project",
        device: str = None
    ):
        self.project_root = Path(project_root)
        self.model_name = model_name
        self.device = torch.device(device if device else ("cuda" if torch.cuda.is_available() else "cpu"))
        
        # Load label mapping
        mapping_file = self.project_root / "dataset" / "label_mapping.json"
        if not mapping_file.exists():
            raise FileNotFoundError(f"Label mapping file not found at: {mapping_file}")
            
        with open(mapping_file, 'r', encoding='utf-8') as f:
            self.label_mapping = json.load(f)
            
        self.num_classes = self.label_mapping['num_classes']
        self.classes = [self.label_mapping['idx_to_label'][str(i)] for i in range(self.num_classes)]
        self.transform = get_eval_transforms(image_size=224)
        
        # Load model weights
        if checkpoint_path is None:
            checkpoint_path = str(self.project_root / "saved_models" / f"{model_name}_best.pth")
            
        self.checkpoint_path = checkpoint_path
        self.model = self._load_model(model_name, checkpoint_path)
        
    def _load_model(self, model_name: str, checkpoint_path: str) -> torch.nn.Module:
        print(f"[*] Loading {model_name} from {checkpoint_path} on {self.device}...")
        model = build_model(model_name, num_classes=self.num_classes, pretrained=False).to(self.device)
        
        if os.path.exists(checkpoint_path):
            checkpoint = torch.load(checkpoint_path, map_location=self.device)
            state_dict = checkpoint['model_state_dict'] if 'model_state_dict' in checkpoint else checkpoint
            model.load_state_dict(state_dict)
            print(f"[+] Loaded trained weights successfully.")
        else:
            print(f"[!] Warning: Checkpoint not found at {checkpoint_path}. Model using random initialization.")
            
        model.eval()
        return model

    def switch_model(self, new_model_name: str, checkpoint_path: str = None):
        """Switches active model architecture without reinitializing configuration."""
        if checkpoint_path is None:
            checkpoint_path = str(self.project_root / "saved_models" / f"{new_model_name}_best.pth")
        self.model_name = new_model_name
        self.checkpoint_path = checkpoint_path
        self.model = self._load_model(new_model_name, checkpoint_path)

    @torch.no_grad()
    def predict(
        self, 
        image_input: Union[str, Image.Image], 
        confidence_threshold: float = 0.50
    ) -> Dict[str, Any]:
        """
        Runs complete inference pipeline on an input image.
        Returns:
            - predicted_class: str
            - confidence_pct: float
            - probabilities: dict (all 12 classes)
            - recommendation: dict
        """
        if isinstance(image_input, str):
            image = Image.open(image_input)
        elif isinstance(image_input, Image.Image):
            image = image_input
        else:
            raise ValueError("Input must be a file path string or PIL Image object.")

        # Ensure RGB conversion
        image_rgb = image.convert("RGB")
        tensor = self.transform(image_rgb).unsqueeze(0).to(self.device)
        
        outputs = self.model(tensor)
        probs = torch.softmax(outputs, dim=1).squeeze(0).cpu().numpy()
        
        top_idx = int(probs.argmax())
        top_class = self.classes[top_idx]
        top_confidence = float(probs[top_idx])
        
        # Build probability dictionary sorted by confidence
        prob_dict = {self.classes[i]: float(probs[i]) for i in range(self.num_classes)}
        sorted_probs = dict(sorted(prob_dict.items(), key=lambda item: item[1], reverse=True))
        
        # Get disposal recommendation
        recommendation = get_disposal_recommendation(
            predicted_class=top_class,
            confidence=top_confidence,
            threshold=confidence_threshold
        )
        
        return {
            "model_used": self.model_name,
            "predicted_class": top_class,
            "confidence": round(top_confidence, 4),
            "confidence_pct": round(top_confidence * 100, 2),
            "is_low_confidence": (top_confidence < confidence_threshold),
            "probabilities": sorted_probs,
            "recommendation": recommendation
        }

if __name__ == "__main__":
    predictor = WastePredictor("custom_cnn")
    test_img = "Waste_Classification_Project/dataset/garbage_classification/metal/metal1.jpg"
    if os.path.exists(test_img):
        res = predictor.predict(test_img)
        print("Prediction result:")
        print(f"Class: {res['predicted_class']} ({res['confidence_pct']}%)")
        print(f"Top 3 classes: {list(res['probabilities'].items())[:3]}")
