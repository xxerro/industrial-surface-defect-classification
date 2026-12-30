# Industrial Surface Defect Classification

Binary image classification for industrial surface inspection. The pipeline extracts handcrafted features from grayscale images and uses a PyTorch multilayer perceptron (MLP) to predict whether a surface is defective. The demo displays the input, Sobel edges, and the FFT spectrum alongside the model's decision.

## Dataset and pipeline

The baseline uses **Class1** from [DAGM 2007](https://zenodo.org/records/12750201), a synthetic benchmark by Matthias Wieler, Tobias Hahn, and Fred A. Hamprecht, licensed under CC BY 4.0. `Class1` identifies a texture and defect domain. The prediction labels are `non_defective` (0) and `defective` (1) in every domain.

1. Keep the official Class1 test split separate. Divide the official training split into stratified training and validation sets (80/20).
2. Compare raw grayscale images with median filtering, CLAHE, and high-boost sharpening applied in sequence.
3. Extract intensity, spatial, edge, texture, and frequency features, including Sobel, GLCM, LBP, Gabor, and FFT statistics.
4. Fit the feature scaler on training data and compare six experiments across preprocessing modes, MLP depths, and optimizers. Select the checkpoint by validation ROC-AUC.
5. Evaluate the checkpoint and generate confusion, ROC, feature importance, and error analysis figures.

## Setup

From the repository root, create a virtual environment with Python 3.10 or newer. Activate it with `.\.venv\Scripts\Activate.ps1` on Windows PowerShell or `source .venv/bin/activate` on macOS/Linux.

```sh
python -m venv .venv
# Activate the environment, then install dependencies.
python -m pip install -r requirements.txt
```

## Run the demo

The repository includes a Class1 checkpoint at `outputs/models/best_mlp.pt`. Run inference on a bundled test image and save a diagnostic figure under `outputs/figures/`.

```sh
python src/05_evaluate_demo.py --image data/raw/Class1/Class1/Test/0001.PNG --no-show
```

## Reproduce the Class1 experiment

The bundled data under `data/raw/Class1/` includes the official Train and Test splits. Run the stages in order.

```sh
python src/01_prepare_data.py
python src/02_preprocessing.py
python src/03_features.py
python src/04_train_mlp.py
python src/05_evaluate_demo.py
```

The scripts write the split manifest to `data/splits.csv` and the feature tables, checkpoint, metrics, and plots to `outputs/`.

### Class1 test results

| Experiment | Accuracy | Precision | Defect recall | F1 | ROC-AUC |
| --- | ---: | ---: | ---: | ---: | ---: |
| Raw · MLP [64, 32] · Adam | 99.65% | 100.00% | 97.18% | 0.9857 | 0.9962 |
| Raw · MLP [64, 32] · SGD | 99.65% | 100.00% | 97.18% | 0.9857 | 0.9932 |
| Enhanced · MLP [64, 32] · Adam | 99.30% | 100.00% | 94.37% | 0.9710 | 0.9930 |

Source: [all six experiments](outputs/experiment_results.csv). The test metrics describe performance on Class1.

![Class1 confusion matrix and ROC curve](outputs/figures/05_confusion_roc.png)

## Evaluate on other DAGM classes

The repository includes the original Test partitions for Class2 through Class5. For additional domains, download the desired archives from the [official DAGM record](https://zenodo.org/records/12750201) and extract each one under `data/external/ClassN/`. Keep each class's original folder structure. The script locates the single `Test/Label/Labels.txt` below each class directory, including when the archive adds a nested class folder.

```text
data/external/
  Class2/
    Test/
      Label/Labels.txt
      ...
  Class3/
    Test/
      Label/Labels.txt
      ...
```

```sh
python src/06_evaluate_cross_class.py --classes 2 3
```

Use `--data-root` for an external dataset location and `--output` for a custom CSV path. The evaluator supports Class2 through Class10 and reads only the official Test split for each requested class. It uses the saved Class1 preprocessing mode, feature order, scaler, model weights, and decision threshold (0.5 for the bundled checkpoint). No additional classes are used to fit parameters or tune the threshold.

The default CSV at `outputs/cross_class_results.csv` reports one row per test domain with sample counts, accuracy, precision, defect recall, F1, ROC-AUC, average precision, and confusion counts. These are cross-domain scores on synthetic textures.

### Measured cross-class results

All three test splits contain 575 images. The same frozen `Exp1_Raw_MLP2_Adam` checkpoint and 0.50 decision threshold were used throughout. Class1 was rescored from its saved test features. Class2 and Class3 features were extracted from the test images in the [Kaggle DAGM mirror](https://www.kaggle.com/datasets/mhskjelvareid/dagm-2007-competition-dataset-optical-inspection).

| Test domain | Defective images | Accuracy | Precision | Defect recall | F1 | ROC-AUC | Average precision | Missed defects | False alarms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Class1 | 71 | 99.65% | 100.00% | 97.18% | 98.57% | 0.9962 | 0.9894 | 2 | 0 |
| Class2 | 84 | 85.39% | 0.00% | 0.00% | 0.00% | 0.0674 | 0.0793 | 84 | 0 |
| Class3 | 84 | 81.39% | 0.00% | 0.00% | 0.00% | 0.1722 | 0.0853 | 84 | 23 |

The Class1 checkpoint missed every defect in both unseen domains at the fixed threshold. Class2's 85.39% accuracy equals the share of non-defective images because it predicted every image as non-defective. In Class3, all 23 defective predictions were false alarms. ROC-AUC below 0.5 in both domains shows that the scores also ranked defects poorly across thresholds.

[Download the measured Class2 and Class3 metrics](outputs/cross_class_results.csv).

## Train on Class1, Class2, and Class3 together

The pooled experiment uses the same raw feature extractor, `[64, 32]` MLP, Adam configuration, weighted binary loss, and 0.50 threshold as the Class1 reference. It keeps the existing Class1 training and validation split. For each of Class2 and Class3, it makes a seeded, stratified 80/20 split of the official Train partition. The scaler is fit on the combined training rows, and early stopping uses only the combined validation rows. Each model is evaluated separately on each domain's original Test partition.

The bundled Class2 and Class3 data under `data/external/` includes both original partitions. The bundled Class1 raw-feature table provides its training, validation, and test rows. The commands below save the additional raw feature tables and fit the pooled model.

```sh
python src/07_train_pooled_mlp.py extract --class 2 --split Train
python src/07_train_pooled_mlp.py extract --class 2 --split Test
python src/07_train_pooled_mlp.py extract --class 3 --split Train
python src/07_train_pooled_mlp.py extract --class 3 --split Test
python src/07_train_pooled_mlp.py fit
```

Pass `--data-root` to the extract commands if the archives were unpacked outside the repository. The fit command saves [the pooled checkpoint](outputs/models/pooled_mlp.pt) and [the six-row model comparison](outputs/pooled_model_comparison.csv).

### Pooled model results

The pooled run used 1,380 training images and 345 validation images, with epoch 67 selected by validation loss. Each test domain contains 575 images. Entries show the **Class1-only → pooled** result on the same test images and at the same decision threshold.

| Test domain | Accuracy | Defect recall | F1 | ROC-AUC | Average precision | Missed defects | False alarms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Class1 | 99.65% → 99.13% | 97.18% → 97.18% | 98.57% → 96.50% | 0.9962 → 0.9987 | 0.9894 → 0.9930 | 2 → 2 | 0 → 3 |
| Class2 | 85.39% → 98.96% | 0.00% → 92.86% | 0.00% → 96.30% | 0.0674 → 0.9924 | 0.0793 → 0.9798 | 84 → 6 | 0 → 0 |
| Class3 | 81.39% → 100.00% | 0.00% → 100.00% | 0.00% → 100.00% | 0.1722 → 1.0000 | 0.0853 → 1.0000 | 84 → 0 | 23 → 0 |

Pooling reduced missed defects from 170 to 8 across the three test sets. It detected 78 of 84 Class2 defects and all 84 Class3 defects. Class1 kept the same two missed defects and gained three false alarms at the fixed threshold. Each texture domain was represented during pooled training, so these scores measure performance on held-out images from those domains.

## Evaluate both checkpoints on unseen Class4 and Class5

Score the frozen Class1-only and pooled Class1–3 checkpoints on the original Class4 and Class5 Test sets. Both use the same raw feature extraction and 0.50 threshold. Each checkpoint uses its own saved training scaler. Class4 and Class5 are excluded from fitting, validation, and threshold selection.

```sh
python src/06_evaluate_cross_class.py --classes 4 5 --compare-pooled
```

The command writes [the unseen-domain comparison CSV](outputs/unseen_class_comparison.csv). The [bundled data and attribution](data/external/README.md) cover the partitions used for this experiment and the earlier pooled run.

### Unseen-domain results

Each test set has 575 images. The results below show **Class1-only → pooled Class1–3**. Both runs use the published checkpoints without updating weights, scalers, or the threshold. All 1,301 bundled Class4 and Class5 source files matched the original DAGM archives by file size and CRC.

| Test domain | Defective images | Accuracy | Defect recall | F1 | ROC-AUC | Average precision | Missed defects | False alarms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Class4 | 68 | 83.83% → 88.17% | 11.76% → 0.00% | 14.68% → 0.00% | 0.5526 → 0.5169 | 0.1791 → 0.1156 | 60 → 68 | 33 → 0 |
| Class5 | 80 | 86.09% → 99.65% | 0.00% → 97.50% | 0.00% → 98.73% | 0.7374 → 1.0000 | 0.3241 → 1.0000 | 80 → 2 | 0 → 0 |

The pooled checkpoint detected 78 of 80 defects on Class5 without false alarms. On Class4 it classified all 575 images as non-defective, so the higher accuracy came from predicting the majority class and it missed all 68 defects. Transfer varied substantially across the two unseen textures.

## Train on Class1 through Class5

The five-domain run uses the same raw features, MLP architecture, optimizer, and 0.50 decision threshold as the Class1–3 checkpoint. The Class1 validation split is carried forward. For Class2 through Class5, each original Train partition is split 80/20 with stratification and seed 42. The scaler is fitted on pooled training rows and the epoch is selected using pooled validation loss. The two saved models are scored on the same original Test images for each of the five domains.

Run the four extraction commands in the Class1–3 section if you have yet to create those feature tables, then run:

```sh
python src/07_train_pooled_mlp.py extract --class 4 --split Train
python src/07_train_pooled_mlp.py extract --class 4 --split Test
python src/07_train_pooled_mlp.py extract --class 5 --split Train
python src/07_train_pooled_mlp.py extract --class 5 --split Test
python src/07_train_pooled_mlp.py fit --through-class 5
```

The command saves the [five-domain checkpoint](outputs/models/pooled_class1_to_5_mlp.pt) and [full comparison CSV](outputs/pooled_class1_to_5_comparison.csv).

### Five-domain results

The new checkpoint used 2,300 training images and 575 validation images. Early stopping selected epoch 50. Each original Test set contains 575 images. Entries show **Class1–3 → Class1–5** at the same 0.50 decision threshold.

| Test domain | Accuracy | Defect recall | F1 | ROC-AUC | Missed defects | False alarms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Class1 | 99.13% → 99.30% | 97.18% → 100.00% | 96.50% → 97.26% | 0.9987 → 0.9996 | 2 → 0 | 3 → 4 |
| Class2 | 98.96% → 98.78% | 92.86% → 94.05% | 96.30% → 95.76% | 0.9924 → 0.9895 | 6 → 5 | 0 → 2 |
| Class3 | 100.00% → 100.00% | 100.00% → 100.00% | 100.00% → 100.00% | 1.0000 → 1.0000 | 0 → 0 | 0 → 0 |
| Class4 | 88.17% → 56.52% | 0.00% → 57.35% | 0.00% → 23.78% | 0.5169 → 0.6003 | 68 → 29 | 0 → 221 |
| Class5 | 99.65% → 100.00% | 97.50% → 100.00% | 98.73% → 100.00% | 1.0000 → 1.0000 | 2 → 0 | 0 → 0 |

Class4 went from detecting zero defects to detecting 39 of 68. That gain came with 221 false alarms and 15.00% precision. Across the five held-out tests, missed defects fell from 78 to 34, while false alarms rose from 3 to 227. The new model was trained with examples from all five texture domains.

### Class4 validation threshold tuning

The Class1–5 checkpoint and its scaler are fixed. The tuning script recreates the original Class4 validation split from its official Train partition. It selects the smallest threshold at or above 0.50 that cuts validation false alarms by at least half. Choosing the smallest qualifying threshold preserves as many detected defects as possible under that budget. The rule selected **0.5909712910652161**. On the 115 validation images, false alarms fell from **44 to 22** and detected defects fell from **13 to 8 of 16**.

The selected threshold was frozen before evaluating the five original Test partitions. Entries show **0.50 → tuned**.

| Test domain | Defects detected | False alarms | Defect recall | F1 |
| --- | ---: | ---: | ---: | ---: |
| Class1 | 71 → 71 of 71 | 4 → 4 | 100.00% → 100.00% | 97.26% → 97.26% |
| Class2 | 79 → 78 of 84 | 2 → 2 | 94.05% → 92.86% | 95.76% → 95.12% |
| Class3 | 84 → 84 of 84 | 0 → 0 | 100.00% → 100.00% | 100.00% → 100.00% |
| Class4 | 39 → 26 of 68 | 221 → 124 | 57.35% → 38.24% | 23.78% → 23.85% |
| Class5 | 80 → 80 of 80 | 0 → 0 | 100.00% → 100.00% | 100.00% → 100.00% |

On Class4, the tuned threshold cut **97 false alarms (43.9%)** and missed **13 additional defects**. Class4 precision rose from 15.00% to 17.33%. Class2 missed one additional defect and the other three classes had identical confusion counts. ROC-AUC and average precision are unchanged because both operating points use the same underlying scores.

After creating the feature tables listed above, reproduce the comparison with:

```sh
python src/08_tune_class4_threshold.py
```

[Validation selection and exact threshold](outputs/class4_threshold_selection.json) · [Full test comparison CSV](outputs/class4_threshold_comparison.csv)
