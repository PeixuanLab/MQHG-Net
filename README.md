# MQHG-Net: Reproducibility Code

This package accompanies the manuscript describing the Multimodal Query-driven Hypergraph Network (MQHG-Net) for predicting Alzheimer's disease pathology. The code includes ADNI preprocessing, the MQHG-Net model, training and evaluation for global Aβ, global tau and 68-ROI tau positivity prediction.

## 1. Code structure

- `main/`: MQHG-Net architecture (`nets.py`), data processing and metrics (`common.py`), training and evaluation (`run.py`).
- `preprocessing/`: ADNI master-table and ROI-threshold scripts; MRI–PET ROI correspondence (`yingshe.txt`).
- `reference/`: Python dependencies and computing environment.

## 2. Environment setup

Python 3.11.7 and PyTorch are used in the reference environment. From the package root:

```bash
python -m pip install -r reference/requirements.txt
```

Alternatively, create the Conda environment using `reference/environment.yml`.

## 3. Data access and preparation

The original ADNI data are not redistributed in this package. Authorized researchers may obtain the required data through the ADNI data access process (https://adni.loni.usc.edu/; https://ida.loni.usc.edu/).


## 4. Model training and internal evaluation

### Primary evaluation

Run the main experiment with cohort-level tau thresholds:

```bash
python main/run.py --seed xx --save-model
```

The script uses participant-level five-fold cross-validation, a 15% inner validation split, training-only normalization and inner-validation checkpoint selection.

```bash
python -c "import subprocess, sys; [subprocess.run([sys.executable, 'main/run.py', '--seed', str(s), '--save-model'], check=True) for s in (42,43,44,45,47,52)]"
```

Additional options are available through `python main/run.py --help`.

## 5. Outputs and performance summaries

By default, each seed produce a separate directory:

- `summary.json`: mean and SD across the five folds for one seed.
- `config.json`: model configuration and ROI order.
- `fold{k}.npz` and `fold{k}_metrics.json`: held-out predictions and evaluation metrics.
- `fold{k}_val.npz`, `fold{k}_aux.json` and `fold{k}_extra.json`: validation predictions, preprocessing settings and additional fold-level results.
- `fold{k}_best.pt`: model checkpoint (with `--save-model`).

