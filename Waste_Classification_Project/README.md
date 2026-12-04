# ♻️ Automated Municipal Solid Waste Classification and Intelligent Recycling Recommendation System Using Deep Learning

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![PyTorch 2.0+](https://img.shields.io/badge/PyTorch-2.0%2B-orange.svg)](https://pytorch.org/)
[![Gradio](https://img.shields.io/badge/Gradio-UI-orange.svg)](https://gradio.app/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

---

## 1. Project Abstract
Municipal Solid Waste (MSW) generation has accelerated exponentially under global urbanization and consumption patterns, placing unprecedented pressure on municipal recycling streams and landfill capacities. Traditional manual sorting in Material Recovery Facilities (MRFs) is hazardous, labor-intensive, and economically inefficient. This project presents an end-to-end, deep-learning-powered computer vision system capable of categorizing municipal solid waste items across **12 distinct categories**: *battery, biological, brown-glass, cardboard, clothes, green-glass, metal, paper, plastic, shoes, trash, and white-glass*. 

The system incorporates rigorous exploratory data analysis, cryptographic (SHA-256) and perceptual (pHash) duplicate detection to prevent data leakage, and duplicate-aware stratified splitting (70% train, 15% validation, 15% test). To tackle severe class imbalance (8.77x ratio) and realistic sensor variance, advanced spatial and photometric augmentations, alongside **MixUp** and **CutMix** regularizations with weighted cross-entropy losses, were deployed. We design, benchmark, and evaluate three distinct architectures: a custom from-scratch 4-block CNN baseline, MobileNetV2, and EfficientNet-B0. On an untouched test set of 2,340 images, **MobileNetV2** emerged as the champion architecture, achieving **89.32% test accuracy** and a **Macro F1-score of 0.8549** with an average inference latency of **22.06 ms per image**. 

The models are integrated into a responsive **Gradio web interface** coupled with a contamination-aware **Intelligent Recycling Recommendation Engine**, providing instant disposal actions, preparation protocols, and critical safety hazard warnings.

---

## 2. Problem Statement
Traditional municipal waste management faces three foundational bottlenecks:
1. **Pervasive Contamination in Recycling Streams:** Single-stream recycling facilities face up to 25% rejection rates due to non-recyclables (e.g. food grease on cardboard, textiles tangling conveyor disks, lithium batteries triggering truck fires).
2. **Subjective Human Sorting:** Manual workers cannot consistently distinguish material polymers (PET vs PP) or subtle glass tint variations at high conveyor speeds.
3. **Information Asymmetry Among End-Users:** Consumers frequently engage in "wishcycling"—placing non-recyclables into blue bins hoping they will be processed—which compromises entire batches of recyclable pulp or cullet.

There is a vital requirement for an automated, lightweight, edge-compatible computer vision system that classifies waste objects accurately from real-world imagery and delivers actionable, contamination-aware disposal recommendations.

---

## 3. Objectives & Scope
- **Objective 1:** Ingest and verify the 12-class Garbage Classification dataset (15,515 images), auditing image dimensions, integrity, and class distributions.
- **Objective 2:** Implement exact (SHA-256) and near-duplicate (pHash) clustering to detect cross-class duplicate anomalies and eliminate train-test data leakage through duplicate-aware group splitting.
- **Objective 3:** Implement standard spatial-photometric augmentations plus advanced MixUp and CutMix augmentations with weighted cross-entropy loss to mitigate class imbalance.
- **Objective 4:** Develop, train, and empirically benchmark three deep learning architectures:
  - Custom 4-block CNN (from-scratch baseline)
  - MobileNetV2 (ImageNet transfer learning)
  - EfficientNet-B0 (compound scaling transfer learning)
- **Objective 5:** Evaluate models on untouched test data using Macro and Weighted F1-scores, precision, recall, confusion matrices, and latency.
- **Objective 6:** Build a production-grade Gradio web application with confidence thresholds, probability visualizations, and intelligent recycling guidance.
- **Scope Clarification:** This project implements an intelligent software-based computer vision classification and recommendation platform. It does not control physical robotic sorting hardware or pneumatic actuators directly.

---

## 4. Literature & Background Overview
Automated waste classification has evolved from classical hand-crafted feature extractors (SIFT, HOG, color histograms with SVMs) toward deep Convolutional Neural Networks (CNNs). Benchmark datasets like *TrashNet* (Yang & Thung, 2016) provided foundational 6-class baselines but lacked critical municipal categories like biological organics, e-waste batteries, shoes, and color-separated glass. 

Recent research emphasizes:
- **Transfer Learning on Inverted Residuals (MobileNetV2):** Sandler et al. (2018) demonstrated that depthwise separable convolutions drastically cut computational parameters while retaining rich discriminative feature maps suitable for resource-constrained edge devices.
- **Compound Scaling (EfficientNet):** Tan & Le (2019) proved that uniformly balancing network depth, width, and resolution optimizes feature representation efficiency.
- **Data Augmentation Regularization (MixUp & CutMix):** Zhang et al. (2017) and Yun et al. (2019) demonstrated that linear feature-label interpolation and patch-replacement prevent overconfident predictions and enforce linear behavior in intermediate representations.

---

## 5. System Architecture & Workflow

```
[Raw Input Images: 15,515 files]
         │
         ▼
[Phase 2: EDA & Integrity Audit] ──► Dimension & Format Checks (0 Corrupted Files)
         │
         ▼
[Phase 3: Hashing & Grouping]   ──► SHA-256 (37 Exact Duplicates) & pHash Clustering (108 Groups)
         │                          Cross-Class Duplicate Anomaly Resolution
         ▼
[Phase 4: Leakage-Free Splitting]─► Train: 10,854 (69.96%) | Val: 2,321 (14.96%) | Test: 2,340 (15.08%)
         │
         ├────────────────────────────────────────┬────────────────────────────────────────┐
         ▼                                        ▼                                        ▼
[Model A: Custom CNN]                    [Model B: MobileNetV2]                 [Model C: EfficientNet-B0]
(4-Block Baseline, 423K params)          (Transfer Learning, 2.2M params)       (Fine-tuned, 4.0M params)
         │                                        │                                        │
         └────────────────────────────────────────┼────────────────────────────────────────┘
                                                  │
                                                  ▼
                                [Phase 8: Empirical Test Benchmark]
                                (Untouched Test Split: 2,340 Images)
                                                  │
                                                  ▼
                               [Champion Selection: MobileNetV2]
                                (89.32% Acc, 0.8549 Macro F1)
                                                  │
                                                  ▼
                                [Phase 9: Gradio Web Application]
                                 ├── Model Switching & Confidence Thresholding
                                 ├── 12-Class Probability Distribution Chart
                                 └── Contamination-Aware Recycling Protocol
```

---

## 6. Dataset Description & Statistics

We utilize the **Garbage Classification (12 Classes)** dataset from Kaggle (`mostafaabla/garbage-classification`). 

| Category | File Count | Percentage (%) | Typical Material Profile |
| :--- | :---: | :---: | :--- |
| **battery** | 945 | 6.09% | Alkaline, lithium-ion, button cells, accumulators |
| **biological** | 985 | 6.35% | Food scraps, fruits, vegetables, biodegradable organic matter |
| **brown-glass** | 607 | 3.91% | Amber beer bottles, medicine jars, brown beverage containers |
| **cardboard** | 891 | 5.74% | Corrugated boxes, packaging cartons, heavy paperboards |
| **clothes** | 5,325 | 34.32% | Fabrics, shirts, pants, textile apparel (*Majority class*) |
| **green-glass** | 629 | 4.05% | Green wine bottles, olive oil containers, soda bottles |
| **metal** | 769 | 4.96% | Beverage cans, soup tins, foil trays, metal caps |
| **paper** | 1,050 | 6.77% | Office paper, newspaper, magazines, clean printed fiber |
| **plastic** | 865 | 5.58% | PET bottles, HDPE jugs, PP tubs, rigid polymer containers |
| **shoes** | 1,977 | 12.74% | Sneakers, leather shoes, boots, footwear assemblies |
| **trash** | 697 | 4.49% | Non-recyclable composite residuals, wrappers, multi-layer items |
| **white-glass** | 775 | 5.00% | Clear flint glass jars, transparent bottles |
| **Total** | **15,515** | **100.0%** | **Image Formats: 15,481 JPEG, 34 PNG** |

### Data Integrity & Imbalance Highlights:
- **Corrupted / Unreadable Images:** 0 (all 15,515 images parsed successfully).
- **Dimension Variation:** Widths range from 51 px to 888 px (median 400 px); Heights range from 100 px to 936 px (median 384 px).
- **Color Space:** 15,481 standard RGB images and 34 indexed palette (`P`) images, necessitating explicit `.convert('RGB')` in preprocessing loaders.
- **Class Imbalance Ratio:** $\frac{5,325 \text{ (clothes)}}{607 \text{ (brown-glass)}} = 8.77\times$. Addressed using **Inverse-Frequency Class Weighting** in the loss function.

---

## 7. Data Cleaning, Duplicate Detection & Splitting

### 7.1 Cryptographic & Perceptual Hashing
- **Exact Duplicates:** 37 files share identical SHA-256 hashes across 18 distinct content signatures.
- **Cross-Class Exact Duplicates:** Detected 3 critical duplicate pairs in the raw dataset that possessed identical SHA-256 bytes but conflicting labels:
  - `metal459.jpg` vs `white-glass412.jpg`
  - `plastic556.jpg` vs `white-glass761.jpg`
  - `plastic159.jpg` vs `white-glass129.jpg`
- **Near-Duplicates:** Using Perceptual Hashing (`pHash`) with a Hamming distance threshold $\le 2$, we identified **108 duplicate/near-duplicate groups** encompassing **227 images**.

### 7.2 Leakage-Free Stratified Group Splitting
To eliminate information leakage between training and testing sets, all images in a duplicate/near-duplicate group are constrained to the **exact same split** using Disjoint Set Union (Union-Find) clustering.
- **Train Set:** 10,854 images (69.96%)
- **Validation Set:** 2,321 images (14.96%)
- **Test Set:** 2,340 images (15.08%)
- **Leakage Verification:** 0 overlapping duplicate groups across splits ($\text{Train} \cap \text{Val} \cap \text{Test} = \emptyset$).

---

## 8. Data Augmentations

To prevent overfitting and simulate real-world municipal camera variance, the training pipeline applies:
1. **Random Resized Crop:** $224 \times 224$ with scale range $[0.8, 1.0]$.
2. **Random Horizontal Flip:** Probability $p = 0.5$.
3. **Random Rotation:** $\pm 15^\circ$ rotation.
4. **Color Jitter:** Brightness ($\pm 0.2$), Contrast ($\pm 0.2$), Saturation ($\pm 0.2$), Hue ($\pm 0.05$).
5. **Random Affine:** Translation ($\pm 8\%$) and Scaling ($[0.95, 1.05]$).
6. **MixUp Augmentation:** $\lambda \sim \text{Beta}(0.4, 0.4)$, blending image pairs and labels:
   $$\tilde{x} = \lambda x_i + (1 - \lambda) x_j, \quad \mathcal{L} = \lambda \mathcal{L}(y_i) + (1 - \lambda) \mathcal{L}(y_j)$$
7. **CutMix Augmentation:** $\lambda \sim \text{Beta}(1.0, 1.0)$, replacing rectangular bounding box regions with patches from another image while scaling the loss to the exact pixel area ratio.

*Validation and test data remain completely untouched by stochastic transformations; they undergo only deterministic $224 \times 224$ resizing and ImageNet normalization.*

---

## 9. Model Architectures & Training Protocols

| Architecture | Total Parameters | Trainable Parameters | Backbone Feature Extraction | Classification Head |
| :--- | :---: | :---: | :--- | :--- |
| **Custom CNN** | 423,596 | 423,596 | 4 Conv-BN-ReLU-MaxPool blocks ($3 \to 32 \to 64 \to 128 \to 256$) | AdaptiveAvgPool2d + Linear(256, 128) + Dropout(0.4) + Linear(128, 12) |
| **MobileNetV2** | 2,239,244 | 2,239,244 | Pretrained Inverted Residual blocks (Depthwise Separable Conv) | Dropout(0.3) + Linear(1280, 12) |
| **EfficientNet-B0** | 4,022,920 | 4,022,920 | Pretrained MBConv blocks with Squeeze-and-Excitation | Dropout(0.3) + Linear(1280, 12) |

### Training Hyperparameters:
- **Loss Function:** Class-Weighted Cross-Entropy Loss:
  $$w_c = \frac{N}{C \cdot N_c}, \quad \mathcal{L} = -\sum_{c=1}^{C} w_c y_c \log(\hat{y}_c)$$
- **Optimizer:** AdamW with weight decay $\lambda = 10^{-2}$.
- **Learning Rate:** $1 \times 10^{-3}$ for Custom CNN; $5 \times 10^{-4}$ for MobileNetV2 and EfficientNet-B0.
- **LR Scheduler:** Cosine Annealing LR ($T_{\max} = \text{epochs}, \eta_{\min} = 0.05 \times \text{lr}$).
- **Early Stopping & Checkpointing:** Best checkpoint saved based on lowest validation loss.

---

## 10. Empirical Results & Benchmark Comparison

All three models were evaluated on the **exact same untouched test set of 2,340 images**:

| Model Architecture | Test Loss | Test Accuracy (%) | Macro F1-Score | Weighted F1-Score | Macro Precision | Macro Recall | Inference Latency (ms/img) | Training Time (s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Custom CNN (Baseline)** | 1.9816 | 29.74% | 0.2767 | 0.2708 | 0.3167 | 0.3747 | **20.59 ms** | **184.5 s** |
| **MobileNetV2 (Champion)** | **0.5002** | **89.32%** | **0.8549** | **0.8914** | **0.8534** | **0.8656** | 22.06 ms | 252.5 s |
| **EfficientNet-B0** | 0.5326 | 88.16% | 0.8361 | 0.8813 | 0.8300 | 0.8463 | 25.13 ms | 305.4 s |

### Per-Class Detailed Breakdown (Champion Model: MobileNetV2):

| Category | Precision | Recall | F1-Score | Support | Key Confusion Patterns |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **battery** | 0.93 | 0.94 | **0.93** | 143 | Minimal confusion with metal cylinders |
| **biological** | 0.95 | 0.89 | **0.92** | 149 | Occasional overlap with brown organic packaging |
| **brown-glass** | 0.83 | 0.90 | **0.86** | 92 | Slight confusion with green glass in dark illumination |
| **cardboard** | 0.88 | 0.90 | **0.89** | 135 | Well-differentiated from clean paper |
| **clothes** | 0.99 | 0.95 | **0.97** | 800 | Near-perfect separation despite high volume |
| **green-glass** | 0.89 | 0.93 | **0.91** | 95 | Clean separation on tinted bottles |
| **metal** | 0.69 | 0.79 | **0.74** | 116 | Confusion with shiny plastic foil packaging |
| **paper** | 0.85 | 0.83 | **0.84** | 158 | Strong separation from cardboard |
| **plastic** | 0.79 | 0.48 | **0.60** | 131 | Transparent plastics confused with clear glass |
| **shoes** | 0.87 | 0.95 | **0.91** | 298 | Robust discrimination from clothing textiles |
| **trash** | 0.83 | 0.93 | **0.88** | 106 | High recall on complex composite residuals |
| **white-glass** | 0.74 | 0.89 | **0.81** | 117 | Clear jars confused with rigid clear PET bottles |

---

## 11. Intelligent Disposal & Recycling Recommendation Mapping

The recommendation engine provides contamination-aware guidance across all 12 categories:

| Class | Recyclability Stream | Preparation Protocol | Contamination & Hazard Warning |
| :--- | :--- | :--- | :--- |
| **battery** | 🔴 Hazardous E-Waste | Tape terminal contacts with clear tape; drop at dedicated kiosk. | **FIRE HAZARD:** Compactor trucks crush batteries, igniting toxic lithium fires. |
| **biological** | 🟢 Compostable / Organics | Remove plastic ties and fruit stickers; drain liquid. | Avoid non-compostable packaging or chemical treatments. |
| **brown-glass** | 🟤 Brown Glass Stream | Rinse residue; remove metal/plastic caps. | Never mix with ceramics, Pyrex, window panes, or mirrors. |
| **cardboard** | 🔵 Paper & Cardboard | Flatten all boxes; remove styrofoam and plastic tape. | **GREASE HAZARD:** Greasy pizza box bottoms cannot be pulped; compost or trash greasy areas. |
| **clothes** | 🟣 Charity Donation / Textile | Wash and bundle matching pairs; keep dry in bags. | **TANGLER HAZARD:** Clothes wrap around MRF sorting shafts, stalling operations. |
| **green-glass** | 🟢 Green Glass Stream | Rinse bottle; keep caps separated. | Do not mix with drinking glasses or porcelain. |
| **metal** | 🟡 Metal Stream | Rinse clean; roll clean aluminum foil into $\ge 5\text{cm}$ balls. | No pressurized aerosol cans or hazardous paint tins. |
| **paper** | 🔵 Clean Fiber Stream | Keep completely dry; remove plastic packaging. | Wet paper or greasy napkins ruin paper recycling batches. |
| **plastic** | 🟡 Rigid Plastic (#1, #2, #5) | Empty liquids; replace plastic caps. | **NO FILM BAGS:** Single-use bags tangle sorting machinery. |
| **shoes** | 🟣 Footwear Recovery | Tie pairs by laces; seek shoe take-back programs. | Multi-material footwear is non-recyclable in standard curbside bins. |
| **trash** | ⚫ Landfill / Waste-to-Energy | Bag tightly; prevent loose litter dispersal. | Check if items can be composted or repaired first. |
| **white-glass** | ⚪ Clear Glass Stream | Rinse food residues; recycle lids with metals. | Heat-resistant borosilicate glass ruins clear cullet batches. |

---

## 12. Project Directory Structure

```
Waste_Classification_Project/
├── dataset/
│   ├── garbage_classification/       # 15,515 images organized in 12 class subdirectories
│   ├── dataset_manifest.csv          # Comprehensive dataset index with SHA-256 and pHash
│   ├── duplicates_report.json        # Duplicate and near-duplicate cluster audit
│   ├── eda_metadata.csv              # Dimensions, formats, and modes metadata
│   ├── label_mapping.json            # Class-to-index mapping and category descriptions
│   ├── train_split.csv               # 70% stratified, leakage-free training split (10,854 images)
│   ├── val_split.csv                 # 15% validation split (2,321 images)
│   └── test_split.csv                # 15% untouched test split (2,340 images)
├── notebooks/
│   ├── Waste_Classification_Google_Colab.ipynb  # End-to-end interactive Colab notebook
│   └── generate_colab_nb.py                     # Notebook generation script
├── src/
│   ├── __init__.py
│   ├── augmentations.py              # Spatial, photometric, MixUp, and CutMix implementations
│   ├── data_preprocessing.py         # SHA-256, pHash, and duplicate-aware group splitting
│   ├── dataset_loader.py             # Custom PyTorch Dataset and class-weighted loaders
│   ├── eda.py                        # Exploratory data analysis and figure generator
│   ├── evaluate.py                   # Benchmark evaluator, classification report & comparative charts
│   ├── models.py                     # Custom CNN, MobileNetV2, and EfficientNet-B0 architectures
│   ├── predict.py                    # Production inference engine with confidence thresholding
│   ├── recommendations.py            # Contamination-aware recycling advice engine
│   └── train.py                      # Training pipeline with AdamW, Cosine Annealing, and MixUp
├── saved_models/
│   ├── custom_cnn_best.pth           # Serialized baseline Custom CNN weights
│   ├── mobilenet_v2_best.pth         # Serialized MobileNetV2 weights (Champion)
│   └── efficientnet_b0_best.pth      # Serialized EfficientNet-B0 weights
├── results/
│   ├── figures/
│   │   ├── augmentations_demo.png
│   │   ├── class_distribution.png
│   │   ├── dimensions_distribution.png
│   │   ├── sample_grid.png
│   │   ├── custom_cnn_training_curves.png
│   │   ├── mobilenet_v2_training_curves.png
│   │   ├── efficientnet_b0_training_curves.png
│   │   ├── custom_cnn_confusion_matrix.png
│   │   ├── mobilenet_v2_confusion_matrix.png
│   │   ├── efficientnet_b0_confusion_matrix.png
│   │   └── model_comparison.png
│   └── metrics/
│       ├── custom_cnn_history.json
│       ├── mobilenet_v2_history.json
│       ├── efficientnet_b0_history.json
│       ├── custom_cnn_test_metrics.json
│       ├── mobilenet_v2_test_metrics.json
│       ├── efficientnet_b0_test_metrics.json
│       ├── model_comparison.json
│       └── model_comparison_table.csv
├── app.py                            # Interactive Gradio Web UI
├── requirements.txt                  # Python dependencies
└── README.md                         # Comprehensive project documentation
```

---

## 13. Installation & Execution Guide

### Step 1: Clone Repository & Create Environment
```bash
git clone <repository_url>
cd computervision/Waste_Classification_Project
python -m venv venv
# On Windows:
.\venv\Scripts\activate
# On Linux/macOS:
source venv/bin/activate
```

### Step 2: Install Dependencies
```bash
pip install -r requirements.txt
```

### Step 3: Run Exploratory Data Analysis (EDA)
```bash
python src/eda.py
```

### Step 4: Run Duplicate Detection & Stratified Splitting
```bash
python src/data_preprocessing.py
```

### Step 5: Train Models
```bash
# Train Custom CNN Baseline
python src/train.py --model custom_cnn --epochs 10 --batch_size 32 --lr 0.001 --use_class_weights --use_mixup_cutmix

# Train MobileNetV2 (Transfer Learning)
python src/train.py --model mobilenet_v2 --epochs 10 --batch_size 32 --lr 0.0005 --use_class_weights --use_mixup_cutmix --pretrained

# Train EfficientNet-B0 (Transfer Learning)
python src/train.py --model efficientnet_b0 --epochs 10 --batch_size 32 --lr 0.0005 --use_class_weights --use_mixup_cutmix --pretrained
```

### Step 6: Evaluate Models & Run Benchmark Comparison
```bash
# Evaluate individual models on untouched test split
python src/evaluate.py --model custom_cnn
python src/evaluate.py --model mobilenet_v2
python src/evaluate.py --model efficientnet_b0

# Run cross-model benchmark comparison and champion selection
python src/evaluate.py --model all
```

### Step 7: Launch Interactive Web Application

#### Option A: Launch BinWise Streamlit Web App (Modern UI from Reference Design)
```bash
streamlit run streamlit_app.py
```
*Access the interface at `http://localhost:8501` featuring the modern BinWise mint layout, upload/camera modes, live guidance, and environmental impact insights.*

#### Option B: Launch Gradio Web Application
```bash
python app.py
```
*Open your browser and navigate to `http://127.0.0.1:7860` to access the Gradio UI.*

---

## 14. Limitations & Future Work
1. **Multi-Object Conveyor Scenes:** Current model accepts single-object centered inputs. Future iterations will incorporate YOLOv8 / RT-DETR object detection to simultaneously segment and classify dense waste streams on fast-moving industrial conveyors.
2. **Transparency Ambiguity:** Clear rigid plastic (PET) and transparent white glass can appear visually identical in standard RGB imagery. Integrating near-infrared (NIR) or hyperspectral imaging sensors will provide polymer-specific spectral reflectance curves to guarantee 100% material distinction.
3. **Robotic Actuation Integration:** Coupling model predictions with robotic delta arms or pneumatic optical sorter air jets to achieve autonomous physical separation.
4. **Edge Deployment:** Exporting the champion MobileNetV2 model to ONNX and TensorRT for deployment on embedded edge devices (NVIDIA Jetson Nano, Raspberry Pi 5 with Google Coral TPU).

---

## 15. Conclusion
This project delivers a complete, reproducible, and contamination-aware automated municipal solid waste classification and recycling recommendation system. By identifying subtle duplicate anomalies and implementing leakage-free group splitting, class-weighted cross-entropy loss, and MixUp/CutMix augmentations, the system overcomes real-world data collection challenges. MobileNetV2 achieved champion status with 89.32% accuracy and 0.8549 Macro F1 on untouched test data while maintaining edge-compatible inference speeds of 22 ms per image. Integrated into an intuitive Gradio web application with contamination warnings and disposal guidelines, the system provides a scalable technical foundation for intelligent circular economy applications.
