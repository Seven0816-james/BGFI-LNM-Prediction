# BGFI-LNM-Prediction

This repository provides the core implementation of the Bilinear Gated Feature Interaction (BGFI) framework for lymph node metastasis (LNM) prediction in high-grade serous ovarian cancer using whole-slide pathology image features and preoperative clinical biomarkers.

## Overview

BGFI integrates multi-scale WSI features extracted by a frozen CONCH visual encoder with a compact set of clinical biomarkers. A clinically guided bilinear gating module is used to modulate patient-level WSI representations for LNM risk prediction.

## Repository structure

```text
BGFI-LNM-Prediction/
├── run_bilinear_gated.py          # Main training and evaluation script
├── zoommil_dual.py                # Topology-aware multi-scale WSI representation module
├── preprocess_conch.py            # CONCH-based WSI feature extraction script
├── sample_clinical_template.csv   # Example clinical CSV format without real patient data
├── requirements.txt               # Python dependencies
├── .gitignore                     # Files excluded from version control
└── README.md                      # Repository description and usage instructions
```

## Main files

- `preprocess_conch.py`: extracts multi-scale CONCH features from WSI files and saves them as H5 files.
- `zoommil_dual.py`: implements the multi-scale attention and topology-aware WSI feature aggregation module.
- `run_bilinear_gated.py`: trains and evaluates the BGFI model using patient-level five-fold cross-validation.

## Data availability

The original WSIs, H5 feature files, patient-level clinical tables, pathology reports, and trained model weights are not included in this repository because of patient privacy protection and institutional ethical restrictions.

Only a fake example CSV template is provided to illustrate the expected input format.

## Expected clinical CSV format

The training script expects a patient-level CSV file with the following columns:

```text
Matched_Filename, LLM_Lymph_Metastasis, 年龄, 绝经时间, 第一次CA125, 第一次人副睾蛋白, 第一次CA153
```

Column descriptions:

- `Matched_Filename`: matched WSI filename, such as `example_001.svs`. The script automatically replaces `.svs` with `.h5` when loading extracted features.
- `LLM_Lymph_Metastasis`: binary LNM label, where `1` indicates LNM-positive and `0` indicates LNM-negative.
- `年龄`: patient age.
- `绝经时间`: menopausal status. Values containing `未绝经` are coded as premenopausal; other values are coded as postmenopausal.
- `第一次CA125`: preoperative CA125 value.
- `第一次人副睾蛋白`: preoperative HE4 value.
- `第一次CA153`: preoperative CA153 value.

## Expected H5 feature format

The training script expects one H5 file per patient in the feature directory. Each H5 file should contain multi-scale CONCH features and coordinates with the following keys:

```text
2.5x_patches, 2.5x_coords
5.0x_patches, 5.0x_coords
10.0x_patches, 10.0x_coords
```

Each `*_patches` dataset stores CONCH feature vectors, and each `*_coords` dataset stores the corresponding patch coordinates.

## Installation

Create a Python environment and install dependencies:

```bash
pip install -r requirements.txt
```

Additional notes:

- CONCH must be installed separately according to the official CONCH instructions.
- OpenSlide must be installed on the system before running WSI preprocessing.
- On Windows, the OpenSlide DLL directory can be specified using the environment variable `OPENSLIDE_DLL_PATH` before running `preprocess_conch.py`.

## Usage

### 1. Extract CONCH features from WSIs

Place WSI files under `./slides` or specify a custom input path:

```bash
python preprocess_conch.py --in_path ./slides --out_path ./features --mode features --dataset BRIGHT --patch_size 224
```

If CONCH access requires a Hugging Face token:

```bash
python preprocess_conch.py --in_path ./slides --out_path ./features --mode features --dataset BRIGHT --patch_size 224 --hf_auth_token YOUR_TOKEN
```

### 2. Train and evaluate BGFI

```bash
python run_bilinear_gated.py --csv_path ./sample_clinical_template.csv --h5_dir ./features --mode both --epochs 25
```

Available model modes:

```text
both      WSI + clinical biomarkers
wsi       WSI-only baseline
clinical  clinical-only baseline
```

Example:

```bash
python run_bilinear_gated.py --csv_path ./data/clinical_data.csv --h5_dir ./features --mode both --epochs 25
```

## Important notes

This repository provides the core research implementation. It is intended for academic reproducibility and method reference, not for direct clinical use.

Before running the code on a new dataset, users should update the CSV column names, file paths, and preprocessing settings according to their own data format.

## Citation

If you use this code, please cite the corresponding paper after publication.

```text
Citation information will be added after publication.
```
