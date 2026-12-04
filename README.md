# ♻️ Automated Municipal Solid Waste Classification & Intelligent Recycling System

An end-to-end computer vision and deep learning platform that classifies municipal solid waste images across **12 material categories** and provides **contamination-aware disposal, preparation, and safety recommendations** through interactive **Streamlit** and **Gradio** web applications.

---

## Key Highlights

- **12 Waste Categories:** `battery`, `biological`, `brown-glass`, `cardboard`, `clothes`, `green-glass`, `metal`, `paper`, `plastic`, `shoes`, `trash`, and `white-glass`.
- **Leakage-Free Data Pipeline:** Exact (`SHA-256`) and perceptual (`pHash`, Hamming distance $\le 2$) duplicate clustering via Union-Find ensures zero duplicate leakage across Train (10,854), Validation (2,321), and Test (2,340) splits of the 15,515-image dataset.
- **Imbalance & Regularization Handling:** Addresses the $8.77\times$ class imbalance (`clothes`: 5,325 vs. `brown-glass`: 607) using inverse-frequency class-weighted Cross-Entropy loss, spatial/photometric augmentations, **MixUp**, **CutMix**, **AdamW**, and **Cosine Annealing LR**.
- **Champion Model (`MobileNetV2`):** Achieves **89.32% test accuracy**, **0.8549 Macro F1**, and **~22.06 ms/image** inference latency on the untouched 2,340-image test set.
- **Dual Web Interfaces:**
  - **BinWise Streamlit App** ([`streamlit_app.py`](streamlit_app.py)): Upload or webcam capture, sidebar model switcher, safety confidence threshold slider, quick test gallery, contamination warnings, environmental impact breakdown, and 12-class probability chart.
  - **Gradio Web App** ([`Waste_Classification_Project/app.py`](Waste_Classification_Project/app.py)): Interactive image classification, prediction history audit log, and category disposal guidelines.

---

## Repository Structure

```text
computervision project/
├── streamlit_app.py                     # Root launcher for the BinWise Streamlit UI
├── README.md                            # Project overview & quick-start guide (this file)
├── garbage_classification/              # Raw 12-class dataset (15,515 images)
├── RealWaste/                           # Additional 9-class waste dataset (4,752 images)
├── trashnet/                            # Additional 6-class benchmark dataset (2,527 images)
└── Waste_Classification_Project/        # Core ML codebase, checkpoints, metrics & docs
    ├── app.py                           # Gradio web application
    ├── streamlit_app.py                 # Synced Streamlit application
    ├── requirements.txt                 # Python dependencies
    ├── README.md                        # Detailed technical report & methodology
    ├── dataset/
    │   ├── garbage_classification/      # 15,515 images in 12 class directories
    │   ├── dataset_manifest.csv         # Full manifest with SHA-256, pHash & group IDs
    │   ├── duplicates_report.json       # Exact & near-duplicate audit summary
    │   ├── eda_metadata.csv             # Image dimensions, formats & color modes
    │   ├── label_mapping.json           # Class indices & category descriptions
    │   ├── train_split.csv              # 70% stratified, leakage-free train split (10,854)
    │   ├── val_split.csv                # 15% validation split (2,321)
    │   └── test_split.csv               # 15% test split (2,340)
    ├── notebooks/
    │   ├── Waste_Classification_Google_Colab.ipynb
    │   └── generate_colab_nb.py
    ├── saved_models/
    │   ├── mobilenet_v2_best.pth        # Champion model weights
    │   ├── efficientnet_b0_best.pth     # EfficientNet-B0 weights
    │   └── custom_cnn_best.pth          # 4-block CNN baseline weights
    ├── results/
    │   ├── figures/                     # EDA plots, training curves & confusion matrices
    │   └── metrics/                     # JSON histories, test metrics & comparison CSV
    └── src/
        ├── eda.py                       # Exploratory data analysis & figure generation
        ├── data_preprocessing.py        # Hashing, duplicate grouping & stratified splitting
        ├── dataset_loader.py            # PyTorch Dataset, DataLoaders & class weights
        ├── augmentations.py             # Standard transforms, MixUp & CutMix
        ├── models.py                    # CustomWasteCNN, MobileNetV2Waste, EfficientNetB0Waste
        ├── train.py                     # Training loop with AdamW & CosineAnnealingLR
        ├── evaluate.py                  # Test evaluation & cross-model comparison
        ├── predict.py                   # WastePredictor inference engine
        └── recommendations.py           # Contamination-aware DISPOSAL_RULES engine
```

---

## Model Benchmark Summary

Evaluated on the untouched test split (`2,340` images):

| Model Architecture | Parameters | Test Accuracy | Macro F1 | Weighted F1 | Latency (ms/img) | Checkpoint |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **MobileNetV2 (Champion)** | 2,239,244 | **89.32%** | **0.8549** | **0.8914** | 22.06 ms | `mobilenet_v2_best.pth` |
| **EfficientNet-B0** | 4,022,920 | 88.16% | 0.8361 | 0.8813 | 25.13 ms | `efficientnet_b0_best.pth` |
| **Custom CNN (Baseline)** | 423,596 | 29.74% | 0.2767 | 0.2708 | **20.59 ms** | `custom_cnn_best.pth` |

---

## Quick Start

### 1. Environment & Dependencies

Requires **Python 3.10+** (verified with Python 3.12).

```bash
python -m venv venv
# Windows:
.\venv\Scripts\activate
# Linux/macOS:
source venv/bin/activate

pip install -r Waste_Classification_Project/requirements.txt
```

### 2. Run the BinWise Streamlit Web App (Recommended)

From the root folder:

```bash
streamlit run streamlit_app.py
```

Then open `http://localhost:8501` in your browser. You can upload an image, capture from webcam, or test with the sidebar **Quick Test Gallery**, switch between all three trained architectures, and adjust the **Safety Confidence Threshold**.

### 3. Run the Gradio Web App (Alternative UI)

```bash
python Waste_Classification_Project/app.py
```

Then open `http://127.0.0.1:7860` in your browser.

---

## Reproducing the Training & Evaluation Pipeline

Run any stage of the pipeline from the repository root (`computervision project/`):

```bash
# 1. Exploratory Data Analysis (EDA)
python Waste_Classification_Project/src/eda.py

# 2. Duplicate Detection & Stratified Group Splitting
python Waste_Classification_Project/src/data_preprocessing.py

# 3. Train Models
python Waste_Classification_Project/src/train.py --model custom_cnn --epochs 10 --batch_size 32 --lr 0.001 --use_class_weights --use_mixup_cutmix
python Waste_Classification_Project/src/train.py --model mobilenet_v2 --epochs 10 --batch_size 32 --lr 0.0005 --use_class_weights --use_mixup_cutmix --pretrained
python Waste_Classification_Project/src/train.py --model efficientnet_b0 --epochs 10 --batch_size 32 --lr 0.0005 --use_class_weights --use_mixup_cutmix --pretrained

# 4. Evaluate Models & Generate Comparison Report
python Waste_Classification_Project/src/evaluate.py --model custom_cnn
python Waste_Classification_Project/src/evaluate.py --model mobilenet_v2
python Waste_Classification_Project/src/evaluate.py --model efficientnet_b0
python Waste_Classification_Project/src/evaluate.py --model all
```

---

## Datasets Included in Workspace

- **`garbage_classification/`** (`15,515` images, 12 classes): Primary dataset used to train, validate, and test the models in `Waste_Classification_Project`.
- **`RealWaste/`** (`4,752` images, 9 classes): Reference real-world waste dataset (`Cardboard`, `Food Organics`, `Glass`, `Metal`, `Miscellaneous Trash`, `Paper`, `Plastic`, `Textile Trash`, `Vegetation`).
- **`trashnet/`** (`2,527` images, 6 classes): Classic TrashNet benchmark dataset (`cardboard`, `glass`, `metal`, `paper`, `plastic`, `trash`).

For complete experimental tables, per-class metrics, augmentation formulas, and disposal rules, see [`Waste_Classification_Project/README.md`](Waste_Classification_Project/README.md).
LIVE DEMO
https://alokraj123746-automated-municipal-solid-wa-streamlit-app-zoiqdv.streamlit.app/

