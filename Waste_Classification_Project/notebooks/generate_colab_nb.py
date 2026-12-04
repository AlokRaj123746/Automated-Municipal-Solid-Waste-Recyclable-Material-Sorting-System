"""
Generates the Waste_Classification_Google_Colab.ipynb notebook
"""

import json
from pathlib import Path

notebook = {
    "cells": [
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "# ♻️ Automated Municipal Solid Waste Classification and Intelligent Recycling Recommendation System\n",
                "### End-to-End Deep Learning with PyTorch, Torchvision, and Gradio\n",
                "\n",
                "This interactive notebook demonstrates the complete end-to-end pipeline:\n",
                "1. **Environment Setup & Dataset Ingestion** (Garbage Classification 12 Classes)\n",
                "2. **Exploratory Data Analysis (EDA)** & Verification\n",
                "3. **Exact & Near-Duplicate Detection** with SHA-256 and Perceptual Hashing (pHash)\n",
                "4. **Leakage-Free Stratified Group Splitting** (70% Train, 15% Val, 15% Test)\n",
                "5. **Data Augmentation** (Spatial/Photometric, MixUp, and CutMix)\n",
                "6. **Model Architectures & Training**:\n",
                "   - Custom CNN (From-scratch Baseline)\n",
                "   - MobileNetV2 (Pretrained Transfer Learning)\n",
                "   - EfficientNet-B0 (Pretrained Fine-tuning)\n",
                "7. **Evaluation & Comparative Benchmark** on Untouched Test Set\n",
                "8. **Interactive Gradio Web Application** with Contamination-Aware Recycling Guidance\n"
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "# 1. Environment Setup & GPU Check\n",
                "!nvidia-smi\n",
                "!pip install -q torch torchvision torchaudio gradio scikit-learn pandas numpy matplotlib seaborn Pillow imagehash scipy"
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "# 2. Clone or Setup Project Repository\n",
                "import os\n",
                "import torch\n",
                "print(f\"PyTorch Version: {torch.__version__}\")\n",
                "print(f\"CUDA Available: {torch.cuda.is_available()}\")\n",
                "device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')\n",
                "print(f\"Active Device: {device}\")"
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "# 3. Run Exploratory Data Analysis\n",
                "!python Waste_Classification_Project/src/eda.py"
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "# 4. Duplicate Detection, Stratified Splitting, and Manifest Generation\n",
                "!python Waste_Classification_Project/src/data_preprocessing.py"
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "# 5. Visualize Data Augmentations (MixUp, CutMix, Affine, Jitter)\n",
                "!python Waste_Classification_Project/src/augmentations.py"
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "# 6. Train Models (Custom CNN, MobileNetV2, EfficientNet-B0)\n",
                "# (On Google Colab GPU, each model trains in 2-3 minutes)\n",
                "!python Waste_Classification_Project/src/train.py --model custom_cnn --epochs 10 --batch_size 64 --lr 0.001 --use_class_weights --use_mixup_cutmix\n",
                "!python Waste_Classification_Project/src/train.py --model mobilenet_v2 --epochs 10 --batch_size 64 --lr 0.0005 --use_class_weights --use_mixup_cutmix --pretrained\n",
                "!python Waste_Classification_Project/src/train.py --model efficientnet_b0 --epochs 10 --batch_size 64 --lr 0.0005 --use_class_weights --use_mixup_cutmix --pretrained"
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "# 7. Comprehensive Evaluation and Benchmark Comparison on Untouched Test Set\n",
                "!python Waste_Classification_Project/src/evaluate.py --model custom_cnn\n",
                "!python Waste_Classification_Project/src/evaluate.py --model mobilenet_v2\n",
                "!python Waste_Classification_Project/src/evaluate.py --model efficientnet_b0\n",
                "!python Waste_Classification_Project/src/evaluate.py --model all"
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "# 8. Launch Interactive Gradio Web Application\n",
                "from Waste_Classification_Project.app import build_gradio_app\n",
                "demo = build_gradio_app()\n",
                "demo.launch(share=True)"
            ]
        }
    ],
    "metadata": {
        "accelerator": "GPU",
        "colab": {
            "provenance": []
        },
        "kernelspec": {
            "display_name": "Python 3",
            "name": "python3"
        },
        "language_info": {
            "name": "python"
        }
    },
    "nbformat": 4,
    "nbformat_minor": 0
}

output_path = Path("Waste_Classification_Project/notebooks/Waste_Classification_Google_Colab.ipynb")
with open(output_path, 'w', encoding='utf-8') as f:
    json.dump(notebook, f, indent=2)
print(f"Colab notebook saved to: {output_path}")
