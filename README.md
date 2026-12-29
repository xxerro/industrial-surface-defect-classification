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

Download the desired class archives from the [official DAGM record](https://zenodo.org/records/12750201) and extract each one under `data/external/ClassN/`. Keep each class's original folder structure. The script locates the single `Test/Label/Labels.txt` below each class directory, including when the archive adds a nested class folder.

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
