"""
Deep Learning Model Architectures for Garbage Classification (12 Classes)
Implements:
1. Custom CNN: Scratch baseline (Conv, BN, ReLU, MaxPool, AdaptiveAvgPool, Dropout, FC).
2. MobileNetV2: Pretrained transfer learning with configurable backbone freezing and unfreezing.
3. EfficientNet-B0: Pretrained compound-scaled CNN fine-tuned for waste classification.
"""

import torch
import torch.nn as nn
from torchvision.models import (
    mobilenet_v2, MobileNet_V2_Weights,
    efficientnet_b0, EfficientNet_B0_Weights
)

class CustomWasteCNN(nn.Module):
    """
    Custom 4-block Convolutional Neural Network built from scratch.
    Serves as an empirical baseline against transfer learning models.
    """
    def __init__(self, num_classes: int = 12, dropout_rate: float = 0.4):
        super(CustomWasteCNN, self).__init__()
        
        # Block 1: 3 -> 32 (224x224 -> 112x112)
        self.block1 = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        
        # Block 2: 32 -> 64 (112x112 -> 56x56)
        self.block2 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        
        # Block 3: 64 -> 128 (56x56 -> 28x28)
        self.block3 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        
        # Block 4: 128 -> 256 (28x28 -> 14x14)
        self.block4 = nn.Sequential(
            nn.Conv2d(128, 256, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        
        # Global Pooling and Regularized Classification Head
        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(256, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout_rate),
            nn.Linear(128, num_classes)
        )
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        x = self.block4(x)
        x = self.global_pool(x)
        logits = self.classifier(x)
        return logits


class MobileNetV2Waste(nn.Module):
    """
    MobileNetV2 adapted for 12-class waste classification.
    Supports transfer learning, backbone freezing, and gradual unfreezing.
    """
    def __init__(self, num_classes: int = 12, pretrained: bool = True, freeze_backbone: bool = False):
        super(MobileNetV2Waste, self).__init__()
        weights = MobileNet_V2_Weights.DEFAULT if pretrained else None
        self.backbone = mobilenet_v2(weights=weights)
        
        if freeze_backbone:
            self.freeze_features()
            
        in_features = self.backbone.classifier[1].in_features
        # Replace 1000-class ImageNet head with 12-class waste classifier
        self.backbone.classifier = nn.Sequential(
            nn.Dropout(p=0.3),
            nn.Linear(in_features, num_classes)
        )
        
    def freeze_features(self):
        """Freezes all feature extraction layers."""
        for param in self.backbone.features.parameters():
            param.requires_grad = False
            
    def unfreeze_features(self, from_layer: int = 0):
        """Unfreezes feature layers from a given index onwards for fine-tuning."""
        for i, layer in enumerate(self.backbone.features):
            requires_grad = (i >= from_layer)
            for param in layer.parameters():
                param.requires_grad = requires_grad
                
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(x)


class EfficientNetB0Waste(nn.Module):
    """
    EfficientNet-B0 adapted for 12-class waste classification.
    High efficiency compound-scaling architecture.
    """
    def __init__(self, num_classes: int = 12, pretrained: bool = True, freeze_backbone: bool = False):
        super(EfficientNetB0Waste, self).__init__()
        weights = EfficientNet_B0_Weights.DEFAULT if pretrained else None
        self.backbone = efficientnet_b0(weights=weights)
        
        if freeze_backbone:
            self.freeze_features()
            
        in_features = self.backbone.classifier[1].in_features
        # Replace classifier head with 12 classes
        self.backbone.classifier = nn.Sequential(
            nn.Dropout(p=0.3),
            nn.Linear(in_features, num_classes)
        )
        
    def freeze_features(self):
        """Freezes all feature extraction layers."""
        for param in self.backbone.features.parameters():
            param.requires_grad = False
            
    def unfreeze_features(self, from_layer: int = 0):
        """Unfreezes feature layers from a given index onwards."""
        for i, layer in enumerate(self.backbone.features):
            requires_grad = (i >= from_layer)
            for param in layer.parameters():
                param.requires_grad = requires_grad
                
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(x)


def build_model(
    model_name: str, 
    num_classes: int = 12, 
    pretrained: bool = True, 
    freeze_backbone: bool = False
) -> nn.Module:
    """
    Factory function to instantiate any of the three models.
    """
    name_clean = model_name.lower().replace("-", "").replace("_", "")
    
    if name_clean in ["customcnn", "custom", "cnn"]:
        return CustomWasteCNN(num_classes=num_classes)
    elif name_clean in ["mobilenetv2", "mobilenet"]:
        return MobileNetV2Waste(num_classes=num_classes, pretrained=pretrained, freeze_backbone=freeze_backbone)
    elif name_clean in ["efficientnetb0", "efficientnet"]:
        return EfficientNetB0Waste(num_classes=num_classes, pretrained=pretrained, freeze_backbone=freeze_backbone)
    else:
        raise ValueError(f"Unknown model name: {model_name}. Choose from ['custom_cnn', 'mobilenet_v2', 'efficientnet_b0']")

def count_parameters(model: nn.Module) -> dict:
    """Calculates total and trainable parameters."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {"total": total, "trainable": trainable}

if __name__ == "__main__":
    dummy_input = torch.randn(2, 3, 224, 224)
    for m_name in ["custom_cnn", "mobilenet_v2", "efficientnet_b0"]:
        try:
            m = build_model(m_name, num_classes=12, pretrained=False)
            out = m(dummy_input)
            params = count_parameters(m)
            print(f"[{m_name.upper()}] Output shape: {out.shape}, Params: {params['total']:,} (Trainable: {params['trainable']:,})")
        except Exception as e:
            print(f"Error testing {m_name}: {e}")
