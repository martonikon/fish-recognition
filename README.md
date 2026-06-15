# 🐟 Zebrafish Re-Identification: A Study of ML Methods for Visual Recognition of Identical-Looking Objects

> **Master's Thesis** — Изследване на методи от машинното обучение за визуално разпознаване (Re-Identification) на идентично изглеждащи обекти

A hybrid AI system for individual re-identification of visually identical moving objects, solving the problem of identity loss during occlusion. The system proves that computer vision can capture microscopic biometric differences and replace invasive physical marking.

---

## 🎯 The Problem

Standard multi-object trackers (YOLO + ByteTrack) lose identity when visually identical objects cross paths or disappear behind occlusions. This project builds a **biometric Re-ID system** that assigns persistent identities to zebrafish — organisms that are biologically uniform and indistinguishable to the human eye at camera resolution.

## 🏗️ Architecture

The system operates in **4 phases**:

```
Frame → [Phase 1: YOLO26] → [Phase 2: ByteTrack] → [Phase 3: Re-ID] → [Phase 4: Hybrid Tracker]
         Detection            Short-term tracking    Biometric matching   Spatial-Visual fusion
```

### Phase 3: Re-ID — Two Iterations

| | V1 (Baseline) | V2 (Bleeding-Edge) |
|---|---|---|
| **Head** | Linear(768→128) | **BNNeck** Linear(768→256) + BatchNorm |
| **Loss** | TripletMarginLoss | **ArcFace + Triplet + CenterLoss** |
| **Issue** | Representation Collapse at 20 epochs | ✅ Stable for 30+ epochs |
| **Separation Gap** | 0.15 | **0.86** (5.7× better) |

### BNNeck Dual-Branch Design (V2)
```
Swin-T Backbone → Linear(768→256) → "Raw Embedding"
                                          │
                                    BatchNorm1d(256) → "BN Embedding"
                                      │         │
                               TripletLoss    ArcFace
                               + CenterLoss   (s=30, m=0.3)
```

## 📊 Results

| Metric | V1 | V2 |
|---|---|---|
| Rank-1 Accuracy | — | **97.7%** |
| mAP | — | **96.0%** |
| Intra-class similarity | ~0.85 | **0.90 ± 0.19** |
| Inter-class similarity | 0.60–0.80 | **0.04 ± 0.24** |
| Separation gap | 0.15 | **0.86** |
| Unique IDs detected | 3 ✅ | 3 ✅ |

### Validation Visualizations

| Cosine Similarity Matrix | PCA Clustering |
|---|---|
| ![Similarity Matrix](similarity_matrix_v2.png) | ![PCA Clusters](pca_clusters_v2.png) |

| Distance Distribution | CMC Curve |
|---|---|
| ![Histogram](distance_histogram_v2.png) | ![CMC](cmc_curve_v2.png) |

## 🔬 Documented Failures (Scientifically Valuable)

### Failure 1: Pose Detection Flaw
- **Setup**: Grayscale input to Swin-T
- **Result**: Network clustered fish by swimming direction (left vs right) instead of identity
- **Root cause**: Grayscale stripped the only discriminative signal (subtle color variations)

### Failure 2: Representation Collapse
- **Setup**: V1 (TripletLoss only) trained for 20 epochs
- **Result**: All embeddings collapsed to a single point (cosine sim > 0.95 for ALL pairs)
- **Root cause**: TripletLoss exhausts hard negatives with 6 classes → zero gradients → collapse

## 🚀 Quick Start

### Prerequisites
```bash
pip install -r requirements.txt
```

### 1. Prepare Data
```bash
python prep_data.py
```

### 2. Train YOLO Detector
```bash
python train_yolo.py
```

### 3. Train Re-ID Model
```bash
# V1 (baseline)
python train_reid.py

# V2 (BNNeck + ArcFace) — recommended
python train_reid_v2.py
```

### 4. Run Inference
```bash
# V2 with hybrid spatial-visual tracker
python index_fish_v2.py
```
Outputs: `final_output_v4_arcface.mp4` + `metrics_v2.csv` + `reid_proof_v2/`

### 5. Validate
```bash
python validate_proof_v2.py
```
Outputs: `similarity_matrix_v2.png`, `pca_clusters_v2.png`, `distance_histogram_v2.png`, `cmc_curve_v2.png`

## 📁 Project Structure

```
├── prep_data.py              # Data preparation (YOLO + Re-ID splits)
├── train_yolo.py             # YOLO26 detector training
├── train_reid.py             # V1: Swin-T + TripletLoss
├── train_reid_v2.py          # V2: BNNeck + ArcFace + Triplet + Center
├── index_fish.py             # V1 inference pipeline
├── index_fish_v2.py          # V2 inference + hybrid tracker
├── validate_proof.py         # V1 validation (PCA, similarity matrix)
├── validate_proof_v2.py      # V2 validation (+ CMC, mAP, histogram)
├── requirements.txt
│
├── v1/                       # Archived V1 baseline
│   ├── train_reid_v1.py
│   ├── index_fish_v1.py
│   └── validate_proof_v1.py
│
├── thesis/                   # Master's thesis chapters (Bulgarian)
│   ├── ch1_introduction.md
│   ├── ch2_literature.md
│   ├── ch3_methodology.md
│   ├── ch4_experiments.md
│   ├── ch5_discussion.md
│   ├── ch6_conclusion.md
│   ├── references.md
│   └── appendix.md
│
├── *.png                     # Validation graphs (V1 & V2)
├── final_output_v3_rgb.mp4   # V1 tracked video
├── final_output_v4_arcface.mp4  # V2 tracked video
├── metrics.csv               # V1 frame-by-frame data
└── metrics_v2.csv            # V2 frame-by-frame data
```

## 🛠️ Tech Stack

| Component | Technology |
|---|---|
| Detection | YOLO26n (Ultralytics) |
| Tracking | ByteTrack |
| Re-ID Backbone | Swin Transformer Tiny (timm) |
| Re-ID Head | BNNeck (Luo et al., 2019) |
| Loss Functions | ArcFace + TripletMarginLoss + CenterLoss (pytorch-metric-learning) |
| Augmentation | RandomRotation(360°), RandomErasing, ColorJitter, Perspective |
| LR Schedule | Linear Warmup → Cosine Annealing |
| Validation | PCA, Cosine Similarity, CMC Rank-1, mAP |

## 📚 Key References

- **BNNeck**: Luo et al., 2019 — *"Bag of Tricks and A Strong Baseline for Deep Person Re-Identification"*
- **ArcFace**: Deng et al., 2019 — *"ArcFace: Additive Angular Margin Loss for Deep Face Recognition"*
- **Swin-T**: Liu et al., 2021 — *"Swin Transformer: Hierarchical Vision Transformer using Shifted Windows"*
- **ByteTrack**: Zhang et al., 2022 — *"ByteTrack: Multi-Object Tracking by Associating Every Detection Box"*
- **CenterLoss**: Wen et al., 2016 — *"A Discriminative Feature Learning Approach for Deep Face Recognition"*
- **Random Erasing**: Zhong et al., 2020 — *"Random Erasing Data Augmentation"*

## ⚠️ Model Weights

Model weights (`.pth`, `.pt`) are not included in this repository due to size (~100MB each). To reproduce:
1. Run `python train_yolo.py` → generates `runs/fish_det2/weights/best.pt`
2. Run `python train_reid_v2.py` → generates `best_reid_v2.pth`

## 📝 License

This project is part of a Master's thesis. For academic use only.
