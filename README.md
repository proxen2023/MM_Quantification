## Overview
A supplement to manuscript "Artificial Intelligence-Assisted Quantification of Pathologic Myopia in Adults Aged 50 Years or Older: The Hong Kong High Myopia Cohort"

MM_Quantification is a pipeline for quantifying pathological changes associated with myopic maculopathy (MM) in color fundus photographs.

The framework performs:

1. Automated lesion segmentation using nnU-Net.
2. Fovea localization.
3. ETDRS-based regional quantification.
4. Comprehensive lesion measurement and reporting.

The pipeline is designed for quantitative analysis of:

- Peripapillary Atrophy (PPA)
- Diffuse Chorioretinal Atrophy (DCA)
- Patchy Chorioretinal Atrophy (PCA), including both META-PM Category 3 and Category 4 (macular atrophy).

---

## Pipeline

```text
Annotated Color Fundus Photographs
        │
        ▼
Train nnU-Net Segmentation Model
        │
        ▼
Train Fovea Localization Model
        │
        ▼
Predict Mask using above Segmentation Model
        │
        ▼
Fovea Localization & Lesion Quantification
        │
        ▼
Visualization Report + CSV Results
```

---


## Model Information

### Segmentation Model

Base Model: nnUNet-v2

Output Classes:

| Label | Color |
|---------|---------|
| Background | Black |
| Optic Disc | Green |
| Peripapillary Atrophy (PPA) | Red |
| Advanced Atrophy | Yellow |
| Diffuse Chorioretinal Atrophy (DCA) | Orange |

### Localization Model

Base Model: ViT-Large (vit_large_patch16_224)


Output:
| Label | Description |
|---------|---------|
| macula | The (x, y) position of fovea |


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
- Fovea
- Optic disc center
- ETDRS grid
- Lesion distribution
- Quantitative measurements

### Quantification Output

For each image the following metrics are generated:

- Optic disc area (DA)
- Horizontal optic disc diameter
- Vertical optic disc diameter (VDD)
- Optic disc center (ODC) location calculated from centroid of optic disc mask
- Fovea location
- Total PPA area (in pixels & in DA)
- Total DCA area (in pixels & in DA)
- Total PCA area (in pixels & in DA)
- DCA area in 9 ETDRS sub-regions (in pixels & in DA)
- Total DCA area within ETDRS grid (in DA)
- PCA area in 9 ETDRS sub-regions (in pixels & in DA)
- Total PCA area within ETDRS grid (in DA)
- Shortest DCA-to-fovea distance (in pixels & in VDD)
- Shortest DCA-to-ODC distance (in pixels & in VDD)
- Shortest PCA-to-fovea distance (in pixels & in VDD)
- Shortest PCA-to-ODC distance (in pixels & in VDD)
- DCA severity level
- PCA severity level
---

### Lesion Severity Definition
Lesion Severity is determined according to lesion involvement within ETDRS regions.

| Severity | Definition |
|-----------|-----------|
| 0 | No visible DCA/PCA |
| 1 | Outside outer ring |
| 2 | Involve Outer ring |
| 3 | Invlove Middle ring |
| 4 | Involve inner circle |

---

