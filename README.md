# MM-Fi Depth & mmWave Radar Heterogeneous Stacking

[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.3+-F7931E.svg)](https://scikit-learn.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

This repository contains the complete experimental pipeline, feature extraction code, four-way ablation benchmarks, hyperparameter sensitivity sweeps, and evaluation notebook for the paper:

> **"Privacy-Preserving Multimodal Activity Recognition via Lightweight Heterogeneous Stacking of Depth and Millimeter-Wave Radar"**

---

## Overview

Continuous workplace activity recognition requires privacy preservation, resilience to furniture occlusion, and low-power edge execution. Optical RGB cameras capture identifiable faces and screens, wearable inertial sensors suffer from daily charging friction and abandonment, and existing MM-Fi deep learning benchmarks rely on GPU hardware with opaque internal representations.

This project implements a lightweight, CPU-only tabular machine learning pipeline on the **MM-Fi (NeurIPS 2023)** dataset fusing **Active Stereo Infrared Depth** (Intel RealSense D435) and **60 GHz millimeter-wave radar** (Texas Instruments IWR6843):
1. **10D Physics-Grounded Windowed Representation:** Compresses raw 16-bit depth maps (`480 x 640`, masked to `500-4500 mm` and projected to 3D meters) and sparse 5D radar point clouds (`<= 10.0 m`) over 15-frame sliding windows (`1.5 s` at `10 Hz`, stride `8`) into 5 spatial depth features and 5 spectral radar features across 40 human subjects and 4 balanced ergonomic classes (`5,760` samples total, `1,440` per class).
2. **Heterogeneous Modality-Matched Stacking (M4):** Pairs a tree-based Depth Random Forest (`n_estimators=100`, `max_depth=8`) with a margin-based Radar RBF-SVM (`C=10.0`, `probability=True`) coordinated by an L2-regularized Logistic Regression meta-learner (`C=0.5`, `passthrough=False`).
3. **Edge Efficiency & Interpretability:** Runs in **11.34 ms** per window on a standard CPU (`2.83 MB` serialized footprint, zero GPU) while exposing an interpretable `4 x 8` sensor-trust weight matrix.

---

## Repository Structure

```text
.
├── ml_paper_dataset.ipynb  # Complete 29-cell notebook (EDA, 10D extraction, 4-way ablation, tuning, visuals)
├── README.md               # Project documentation and benchmark summary
├── requirements.txt        # Python dependency specifications
└── LICENSE                 # MIT License
```

---

## Quickstart (Google Colab CPU)

All experiments and CPU latency benchmarks in the paper were executed in **Google Colab** using a standard **CPU runtime** (no GPU required).

### 1. Download the MM-Fi Dataset
This repository does **not** redistribute any MM-Fi dataset files. Obtain `MMFi_Dataset.zip` directly from the official dataset providers:
* Official MM-Fi Project Page: [https://ntu-aiot-lab.github.io/mm-fi](https://ntu-aiot-lab.github.io/mm-fi)
* Official MM-Fi Toolbox: [https://github.com/ybhbingo/MMFi_dataset](https://github.com/ybhbingo/MMFi_dataset)

Upload `MMFi_Dataset.zip` to your Google Drive (e.g., `/MyDrive/machine_learning/MMFi Dataset/MMFi_Dataset.zip`, or update `zip_path` in Cell 3 to match your Drive path).

### 2. Open and Run in Google Colab
1. Open `ml_paper_dataset.ipynb` in [Google Colab](https://colab.research.google.com/).
2. Select **Runtime -> Change runtime type -> CPU** (all `scikit-learn` pipelines run on CPU).
3. Run all cells. Cell 2 mounts Google Drive, and Cell 11 automatically caches the extracted 10D windowed `.npy` matrices (`X_depth_windowed.npy`, `X_radar_windowed.npy`, `X_fused_windowed.npy`, `y_labels_windowed.npy`, `subject_ids_windowed.npy`) to Drive so subsequent runs skip ZIP parsing.

*(If you adapt the notebook for local Jupyter execution, install the dependencies listed in `requirements.txt` and point Cell 3 to your local `MMFi_Dataset.zip` path.)*

---

## Verified Benchmark Results (MM-Fi, 40 Subjects, 5,760 Windows)

### Tuned Four-Way Multimodal Ablation (`Mean +/- 1 SD` across 5 Folds)

| Model Architecture | Input Modality | Stratified 5-Fold (%) | GroupKFold Unseen (%) | Unseen Macro F1 | CPU Latency (ms) | Footprint |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **M1: Depth (5D RF)** | 5D Depth | 61.06 +/- 1.44 | 46.11 +/- 2.12 | 0.4560 | 7.51 +/- 1.00 | 2.60 MB |
| **M2: Radar (5D SVM)** | 5D Radar | 71.84 +/- 1.35 | 66.61 +/- 5.20 | 0.6621 | 0.81 +/- 0.18 | 0.22 MB |
| **M3: Early (10D RF)** | 10D Concatenated | 76.48 +/- 0.99 | 66.70 +/- 2.55 | 0.6646 | 9.27 +/- 2.40 | 2.69 MB |
| **M4: Stacking (Tuned)** | **8D Base Probs** | **77.69 +/- 2.04** | **69.69 +/- 2.69** | **0.6955** | **11.34 +/- 1.56** | **2.83 MB** |

* **Base-Learner Pairing Verified:** RF outperforms RBF-SVM on 5D Depth (`61.06%` vs. `50.92%` CV; `46.11%` vs. `44.03%` unseen), whereas RBF-SVM outperforms RF on 5D Radar (`71.84%` vs. `67.15%` CV; `66.61%` vs. `62.80%` unseen).
* **Cross-Subject Generalization:** A supplementary 10D Early RBF-SVM scores `81.65%` in-distribution but drops `15.28 pp` to `66.37%` on unseen subjects, whereas Tuned M4 achieves `+23.58 pp` over Depth, `+3.08 pp` over Radar, and `+2.99 pp` over M3 Early RF on unseen participants.

---

## License & Dataset Terms

* **Source Code (Free to Use):** All original code, feature extraction pipelines, and notebooks in this repository are freely available under the [MIT License](LICENSE).
* **MM-Fi Dataset Terms:** This repository does **not** host or redistribute any MM-Fi dataset files. Users must download the dataset directly from the official MM-Fi authors and strictly follow the dataset provider's own license, terms of use, and attribution rules.
* **MM-Fi Dataset Citation:** J. Yang et al., "MM-Fi: Multi-modal non-intrusive 4D human dataset for versatile wireless sensing," in *Advances in Neural Information Processing Systems (NeurIPS)*, vol. 36, 2023.
