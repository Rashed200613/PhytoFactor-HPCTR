# PhytoFactor-HPCTR

**Taxonomy-Aware Prototype-Conditioned Task Routing for Joint Plant Disease Recognition, Lesion Segmentation, and Coverage Estimation**

PhytoFactor-HPCTR is a multi-task deep-learning framework for jointly performing:

1. **Host–disease recognition** across 115 fine-grained combinations;
2. **Binary lesion segmentation** to localize diseased regions; and
3. **Image-level lesion-coverage estimation** to quantify the fraction of the complete image annotated as diseased.

The framework is evaluated on the PlantSegV2 (PlantSeg v4) dataset and is designed to exploit the hierarchical host–disease taxonomy while addressing long-tailed class distributions and the need to share information across related diagnostic tasks.

---

## Table of Contents

- [Overview](#overview)
- [Key Contributions](#key-contributions)
- [Method: PhytoFactor-HPCTR](#method-phytofactor-hpctr)
- [Dataset](#dataset)
- [Experimental Setup](#experimental-setup)
- [Results](#results)
- [Repository Contents](#repository-contents)
- [Getting Started](#getting-started)
- [Reproducing the Experiments](#reproducing-the-experiments)
- [Evaluation Metrics](#evaluation-metrics)
- [Limitations](#limitations)
- [Citation](#citation)
- [Data Availability](#data-availability)
- [Acknowledgements](#acknowledgements)
- [Contact](#contact)

---

## Overview

Plant disease diagnosis from field images involves more than assigning a disease label. A useful automated system should identify the host–disease combination, locate visible lesions, and estimate how much of the image is occupied by diseased tissue.

PhytoFactor-HPCTR addresses these related tasks using a shared **ConvNeXt-Tiny** encoder and a hierarchical multi-task architecture. Its central component, **Hierarchical Prototype-Conditioned Task Routing (HPCTR)**, uses visual features and a probability-weighted class-prototype context to allocate features to identity, lesion-localization, and coverage-estimation streams at multiple scales.

The model also uses directed information transfer from identity to lesion localization and from lesion localization to coverage estimation. A top-down decoder predicts the binary lesion mask, while an ambiguity-aware fusion mechanism combines mask-derived coverage with a direct regression estimate.

> **Coverage definition:** In this study, lesion coverage is the fraction of all image pixels marked as diseased in the original, native-resolution annotation mask. It is an image-level quantity and is not a leaf-area-normalized agronomic disease-severity score.

## Key Contributions

- A multi-task framework for 115-way host–disease recognition, binary lesion segmentation, and image-level lesion-coverage estimation.
- A hierarchical taxonomy prior using the 34-host and 69-disease-type label structure.
- Learnable class prototypes that contribute to fine-grained recognition and condition multi-scale feature routing.
- HPCTR blocks that allocate features to identity, lesion, and coverage streams at four encoder scales.
- Directed identity-to-lesion and lesion-to-coverage feature transfer.
- An ambiguity-aware coverage head that fuses mask-derived and directly regressed coverage estimates.
- Protocol-controlled comparisons with four hierarchical multi-task baselines and component ablations.

## Method: PhytoFactor-HPCTR

### Architecture

The main components are:

1. **Shared encoder:** ImageNet-1K-pretrained ConvNeXt-Tiny extracts four hierarchical feature maps.
2. **Taxonomy- and prototype-aware recognition:** Combination, host, and disease-type classifiers are combined with a learnable prototype classifier and a bounded taxonomy prior.
3. **Prototype-conditioned routing:** At each of four feature scales, an HPCTR block uses the visual representation and soft prototype context to allocate features among three task streams.
4. **Directed feature transfer:** Identity features inform lesion features; lesion features subsequently inform coverage features.
5. **Lesion decoder:** A top-down FPN-style decoder predicts a binary lesion-probability map.
6. **Coverage estimation:** A learned gate combines mask-derived coverage with a direct regression prediction, using routed features and a probability-ambiguity statistic.

### Model outputs

| Output | Description |
|---|---|
| Host–disease class | 115-way image-level prediction |
| Host class | Auxiliary 34-way prediction |
| Disease type | Auxiliary 69-way prediction |
| Lesion mask | Binary pixel-level lesion-probability map |
| Lesion coverage | Scalar in the range [0, 1], representing the fraction of the complete image annotated as diseased |

## Dataset

Experiments use the **PlantSeg v4 `plantsegv2.zip` package**, also referred to as PlantSegV2 in the paper. The dataset package is archived under Zenodo DOI [10.5281/zenodo.13958858](https://doi.org/10.5281/zenodo.13958858) and was accessed through the [PlantSeg Kaggle dataset](https://www.kaggle.com/datasets/weitianqi/plantseg).

The experiments use the release containing **11,458 diseased images with corresponding lesion masks**.

### Official split counts used

| Split | Images | Purpose |
|---|---:|---|
| Training | 7,916 | Model training |
| Validation | 1,247 | Checkpoint selection and early stopping |
| Test | 2,295 | Final held-out evaluation |
| **Total** | **11,458** | |

The 115 host–disease combinations map to 34 hosts and 69 disease types. In the training split, class counts range from 5 to 271 images (median: 53), corresponding to a maximum-to-minimum frequency ratio of 54.2.

**Important dataset-version note:** These experiments refer specifically to the PlantSeg v4 `plantsegv2.zip` package and its supplied split assignments. They should not be assumed to use the same data membership or counts as later revised PlantSeg releases.

### Preprocessing

- RGB images are resized to **512 × 512** using bilinear interpolation with antialiasing.
- Binary masks are resized using nearest-neighbor interpolation.
- Images are normalized using ImageNet channel statistics.
- The image-level coverage target is calculated from the original native-resolution mask before resizing.

### Training augmentation

- Horizontal flip: probability 0.50.
- Vertical flip: probability 0.10.
- Random 90°, 180°, or 270° rotation: total probability 0.25.
- Color jitter: probability 0.70; brightness, contrast, and saturation multipliers sampled from [0.87, 1.13], with hue perturbation within ±0.025.
- Geometric transformations are applied consistently to images and masks.

Please obtain the dataset from its official distribution and follow the dataset provider's access conditions and terms.

## Experimental Setup

The main experiment uses seed 42 and the supplied training, validation, and test partitions.

| Setting | Configuration |
|---|---|
| Backbone | ConvNeXt-Tiny, ImageNet-1K pretrained |
| Input resolution | 512 × 512 |
| Optimizer | AdamW |
| AdamW betas | (0.9, 0.999) |
| Weight decay | 0.05 |
| Backbone base learning rate | 3 × 10⁻⁵ |
| Newly initialized modules learning rate | 3 × 10⁻⁴ |
| Learning-rate schedule | 2-epoch linear warm-up followed by cosine decay |
| Per-device mini-batch | 2 |
| Gradient accumulation | 2 optimization steps |
| Effective batch size | 4 |
| Gradient clipping | 1.0 |
| Precision | Mixed precision |
| Maximum training duration | 34 epochs |
| Early stopping | Patience of 9 validation epochs |
| Model selection | Validation composite score |
| Final evaluation checkpoint | Validation-selected EMA checkpoint |
| Primary inference | Single, unaugmented image view |

The EMA decay is updated according to the schedule described in the paper. The EMA model is used for validation, checkpointing, and final test evaluation.

### Baselines

The study compares PhytoFactor-HPCTR with four protocol-controlled hierarchical multi-task baselines:

- ResNet50–U-Net–HierMTL
- DeepLabV3+–ResNet50–HierMTL
- Swin-T–FPN–HierMTL
- ConvNeXt-Tiny–FPN–HierMTL

The ConvNeXt-Tiny–FPN–HierMTL model is the backbone-matched control. The baselines use the same data partitions, input resolution, task supervision, and architecture-independent loss components.

## Results

The following results are from the validation-selected EMA model evaluated on the held-out PlantSegV2 test set (**n = 2,295**). Primary results use single-view inference.

| Task | Metric | Test result |
|---|---|---:|
| Host–disease recognition | Accuracy | **81.92%** |
| Host–disease recognition | Macro-F1 | **75.19%** |
| Binary lesion segmentation | Pooled binary IoU | **71.32%** |
| Binary lesion segmentation | Pooled binary Dice | **83.26%** |
| Joint recognition–localization | Factorized mIoU | **48.00%** |
| Lesion-coverage estimation | MAE | **0.0497** |
| Lesion-coverage estimation | R² | **0.7901** |

### Comparison with the backbone-matched control

| Metric | PhytoFactor-HPCTR | ConvNeXt-Tiny–FPN–HierMTL |
|---|---:|---:|
| Accuracy | 81.92% | 81.13% |
| Macro-F1 | 75.19% | 74.68% |
| Pooled binary IoU | 71.32% | 69.20% |
| Pooled binary Dice | 83.26% | 81.79% |
| Factorized mIoU | 48.00% | 45.78% |
| Coverage MAE | 0.0497 | 0.0553 |
| Coverage R² | 0.7901 | 0.7797 |

The factorized mIoU combines image-level disease identity with pixel-level lesion localization. It is **not directly equivalent** to conventional semantic-segmentation mIoU, where each pixel receives an independent disease-class prediction.

The reported comparisons are outcomes from the evaluated seed-42 runs. They should not be interpreted as statistically validated rankings or evidence of between-seed robustness.

## Repository Contents

The repository should contain the source code and notebooks needed to inspect and reproduce the experiments. A suggested organization is:

```text
PhytoFactor-HPCTR/
│
├── README.md
├── LICENSE
├── requirements.txt
│
├── notebooks/
│   ├── 01_dataset_preparation.ipynb
│   ├── 02_model_training.ipynb
│   ├── 03_baseline_experiments.ipynb
│   ├── 04_ablation_studies.ipynb
│   └── 05_test_evaluation.ipynb
│
├── src/
│   ├── dataset.py
│   ├── model.py
│   ├── hpctr.py
│   ├── losses.py
│   ├── metrics.py
│   └── utils.py
│
├── configs/
│   └── config.yaml
│
├── results/
│   └── .gitkeep
│
└── figures/
    └── .gitkeep
```

This is a **suggested layout**, not a claim that every listed file is already present. Adjust the tree to match the actual files committed to the repository. Do not upload the PlantSeg dataset or large checkpoints unless you have the rights and a suitable hosting arrangement.

## Getting Started

### 1. Clone the repository

```bash
git clone https://github.com/Hiron0909/PhytoFactor-HPCTR.git
cd PhytoFactor-HPCTR
```

### 2. Create a Python environment

```bash
python -m venv .venv
source .venv/bin/activate
```

On Windows:

```powershell
.venv\Scripts\activate
```

### 3. Install dependencies

If a `requirements.txt` file is provided:

```bash
pip install -r requirements.txt
```

The model-profile environment reported in the paper used Python 3.10.19 and PyTorch 2.5.1 with CUDA 12.4. Training and inference require a compatible PyTorch installation and a GPU with sufficient memory. Exact package versions should be taken from the repository's environment or requirements file.

### 4. Prepare the dataset

Download the PlantSeg v4 package from the official dataset source and arrange the files according to the dataset loader implemented in the repository. Keep the original train/validation/test assignments. The expected split counts are 7,916, 1,247, and 2,295 images, respectively.

### 5. Run the notebooks or scripts

Use the training and evaluation entry points actually provided in the repository. The notebook and script names in the suggested directory tree above are examples; replace them with the exact commands and filenames after the code has been uploaded.

## Reproducing the Experiments

For a faithful reproduction of the reported results:

1. Use the PlantSeg v4 `plantsegv2.zip` release specified in the paper.
2. Retain the supplied train, validation, and test partitions.
3. Use the 512 × 512 input resolution and the preprocessing and augmentation settings described above.
4. Set the random seed to 42 for the reported main run.
5. Use the training configuration and loss definitions implemented in the released code.
6. Select the checkpoint using the validation procedure; do not use the test set for model selection.
7. Evaluate the validation-selected EMA checkpoint on the held-out test set.
8. Report single-view inference as the primary result. Treat three-view flip test-time augmentation as a separate secondary analysis.

The paper reports a maximum of 34 training epochs, with early stopping after nine consecutive validation epochs without improvement. The selected EMA checkpoint was from epoch 18; training stopped at epoch 27.

## Evaluation Metrics

- **Accuracy:** Top-1 accuracy over the 115 host–disease combination classes.
- **Macro-F1:** Macro-averaged F1 over the 115 combination classes, giving equal weight to represented classes.
- **Pooled binary IoU and Dice:** Computed from test-set pixel-level true positives, false positives, and false negatives pooled across images.
- **Factorized mIoU:** Combines image-level host–disease identity with binary lesion localization, with disease-class macro averaging. It is a distinct metric from conventional 115-class semantic segmentation mIoU.
- **Coverage MAE and RMSE:** Absolute and squared-error measures on the native [0, 1] image-level coverage scale.
- **Coverage R²:** Coefficient of determination for the image-level coverage prediction.

## Limitations

The results should be interpreted in light of the limitations discussed in the paper:

- The main experiment and component ablations are single-seed runs; repeat-seed experiments are needed to estimate variability.
- The long-tailed recognition problem remains: test accuracy decreases from 86.59% for head classes to 66.79% for tail classes.
- The experiments use one specific PlantSeg v4 release and its supplied partitions. Independent-dataset validation and evaluation on other release versions remain necessary.
- The filename-based split-integrity check does not constitute a perceptual near-duplicate audit.
- Image-level lesion coverage is normalized by the complete image area, not visible leaf area, and should not be interpreted as an agronomic disease-severity grade.
- Factorized mIoU is not directly comparable with conventional per-pixel semantic-segmentation mIoU reported by other studies.
- Reported improvements over matched baselines are based on the evaluated runs and do not establish statistical significance or stable component effects.

## Citation

If you use this code or build on this work, please cite the associated paper:

```text
Faisal Iqbal Hiron, Md. Maksudul Hasan, Umme Habiba Antora, and Md. Anwar Hossain.
PhytoFactor-HPCTR: Taxonomy-Aware Prototype-Conditioned Task Routing for Joint Plant
Disease Recognition, Lesion Segmentation, and Coverage Estimation.
Frontiers in Plant Science.
```

Add the final volume, article number, year, and DOI here once the publication details are available.

## Data Availability

- **PlantSeg dataset (Kaggle):** https://www.kaggle.com/datasets/weitianqi/plantseg
- **PlantSeg v4 Zenodo record:** https://doi.org/10.5281/zenodo.13958858
- **Source code and notebooks:** https://github.com/Hiron0909/PhytoFactor-HPCTR

The dataset is provided by its respective authors. Please consult the original dataset record for access conditions, licensing, and citation requirements.

## Acknowledgements

The authors acknowledge Pabna University of Science and Technology, Bangladesh, for institutional and logistical support.

## Contact

For questions about the method or implementation, please open an issue in this GitHub repository or contact the corresponding author through the contact details provided in the paper.
