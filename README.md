## Overview

MM_Quantification is an automated pipeline for quantifying pathological changes associated with myopic maculopathy from color fundus photographs.

The framework performs:

1. Automated lesion segmentation using nnU-Net.
2. Macular fovea localization.
3. Optic disc center localization.
4. ETDRS-based regional quantification.
5. Comprehensive lesion measurement and reporting.

The pipeline is designed for quantitative analysis of:

- Peripapillary Atrophy (PPA)
- Diffuse Chorioretinal Atrophy (DCA)
- Patchy Chorioretinal Atrophy (PCA)

---

## Pipeline

```text
Fundus Photograph
        │
        ▼
nnU-Net Segmentation
        │
        ▼
Macula & Disc Localization
        │
        ▼
ETDRS Grid Construction
        │
        ▼
Lesion Quantification
        │
        ▼
Visualization Report + CSV Results
```

---


## Installation

### 1. Create a Conda Environment

```bash
conda create -n mm_quantification python=3.10 -y
conda activate mm_quantification
```

### 2. Clone the Repository

```bash
git clone https://github.com/proxen2023/MM_quantification.git

cd MM_quantification
```

### 3. Install Dependencies


```bash
pip install -r requirements.txt
```

---

## Download Pretrained Models

Download pretrained weights from Hugging Face:

```text
https://huggingface.co/proxen2026/MM_quantification
```

Place the downloaded files according to the following structure:

```text
MM_quantification/
│
├── nnUNet_results/
│   └── Dataset005_Myopia_Merged_v1/
│       ├── dataset.json
│       ├── plans.json
│       └── nnUNetTrainer__nnUNetPlans__2d/
│           └── fold_all/
│               └── checkpoint_best.pth
│
├── localization_model_weight/
│   └── best_model.pth
├── step1_run_nnunet_inference.py
├── step2_run_localization_and_EDTRS_analysis.py
```

---

## Usage

### Step 1: Run Lesion Segmentation

```bash
python step1_run_nnunet_inference.py
```

Outputs:

```text
Segmentation masks
```

---

### Step 2: Run Localization and ETDRS Quantification

```bash
python step2_run_localization_and_EDTRS_analysis.py
```

Outputs:

```text
ETDRS quantification results
```

---


## Model Information

### Segmentation Model

Base Model: nnUNet-v2

Finetuned on: Color fundus photographs captured by ZEISS CLARUS 500 and EIDON.

Output Classes:

| Label | Color |
|---------|---------|
| Background | Black |
| Optic Disc | Green |
| Peripapillary Atrophy (PPA) | Red |
| Patchy Chorioretinal Atrophy (PCA) | Yellow |
| Diffuse Chorioretinal Atrophy (DCA) | Orange |

### Localization Model

Base Model: ViT-Large (vit_large_patch16_224)

Finetuned on: Color fundus photographs captured by ZEISS CLARUS 500 and EIDON.

Output:
| Label | Description |
|---------|---------|
| macula | The (x, y) position of macula in the fundus image |
| optic_disc_centre | The (x, y) position of optic disc centre in the fundus image|

## Quantification Results
### Output Structure

```text
output_path/
└── YYYYMMDD_HHMMSS_ETDRS_Results/
├── color_masks/
├── visualizations/
│ ├── xxx_report.png
│ └── ...
│
└── etdrs_analysis_summary_detailed.csv
```
---

### Visualization Report

Each report contains:
- Original image
- Segmentation overlay
- Macular center
- Optic disc center
- ETDRS grid
- Lesion distribution
- Quantitative measurements

### Quantification Output

For each image the following metrics are generated:

- Optic disc area
- Horizontal optic disc diameter
- Vertical optic disc diameter
- Fovea-to-disc distance
- Total PPA area
- Total DCA area
- Total PCA area
- Distance from lesion to macula
- Distance from lesion to optic disc
- ETDRS regional lesion distribution
- Severity level
---

### Severity Definition
Severity is determined according to lesion involvement within ETDRS regions.

| Severity | Definition |
|-----------|-----------|
| 0 | No such lesion |
| 1 | Outside ETDRS region |
| 2 | Outer ETDRS ring |
| 3 | Inner ETDRS ring |
| 4 | Central ETDRS circle |



## License

This project is released under the MIT License.

---

