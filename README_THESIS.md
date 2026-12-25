# Anomalous Sound Detection — Bachelor's Thesis

A machine-learning system for detecting anomalous sounds from industrial machines,
built on top of the [DCASE 2025 Challenge Task 2](https://dcase.community/challenge2025/) baseline.

The core contribution is a **U-Net Denoising AutoEncoder with KL regularisation**
(`autotrash_cnn_dae_kl`), trained on the AutoTrash machine type from the DCASE 2025
evaluation dataset.  An interactive web app lets you explore predictions, compare
ablation runs, and trigger new training runs from the browser.

---

## What this project does

An autoencoder learns what "normal" machine sounds look like from log-mel spectrograms.
At test time, sounds that reconstruct poorly are flagged as anomalous.  The thesis
extends the official DCASE baseline with four additions:

| Addition | What it does |
|---|---|
| U-Net skip connections (narrowed) | Gives the decoder local detail without letting anomalies reconstruct too easily |
| Denoising training | Corrupts input patches with noise; forces the model to learn robust features |
| Domain-balanced reconstruction | Weights source and target domain losses equally to reduce domain bias |
| Annealed KL regularisation | Keeps the latent space smooth, improving generalisation |

A full ablation study (`ablation_00` → `ablation_03`) measures the contribution of
each addition.

---

## Repo structure

```
networks/
  autotrash_cnn_dae_kl/   ← thesis model (U-Net DAE + KL)
  dcase2023t2_ae/         ← original baseline autoencoder
datasets/                 ← dataset loaders and metadata CSVs
tools/                    ← helper scripts (metrics, plots, export)
webapp/                   ← Flask web app for interactive exploration
  app.py
  static/
  templates/
01_train_2026t2.sh        ← train on DCASE 2026 dev data
02a_test_2026t2.sh        ← test (MSE scoring)
02b_test_2026t2.sh        ← test (Mahalanobis scoring)
03_summarize_results.sh   ← summarise results to CSV
baseline.yaml             ← all hyperparameters
requirements.txt          ← Python dependencies
```

Folders excluded from git (too large or regenerable):
- `data/` — audio datasets (download via `data_download_2026dev.sh`)
- `models/saved_model/` — trained `.pth` weights
- `logs/` — per-epoch loss CSVs
- `results/dev_data/` and `results/eval_data/` — anomaly score CSVs

---

## Setup

**Requirements:** Python 3.11, CUDA 11.8

```bash
# 1. Create and activate a virtual environment
python -m venv .venv
.venv\Scripts\activate        # Windows
# source .venv/bin/activate   # Linux / macOS

# 2. Install dependencies
pip install -r requirements.txt

# 3. Download the DCASE 2025 evaluation dataset
#    (AutoTrash machine type, ~2 GB)
#    See datasets/download_path_2025.yaml for the Zenodo links,
#    or run the download script on Linux:
# bash tools/data_download_2025.sh
```

---

## Running the thesis model

```bash
# Train the AutoTrash U-Net DAE
python train.py \
  --model autotrash_cnn_dae_kl \
  --dataset DCASE2025T2AutoTrash \
  --eval --score MSE --mono True \
  --export_dir best_model_final \
  --seed 13711

# Test (MSE scoring)
bash 02a_test_2026t2.sh -d
```

All hyperparameters (epochs, batch size, latent dim, etc.) can be changed in
`baseline.yaml` or passed as command-line flags.  See `python train.py --help`.

---

## Web app

```bash
cd webapp
pip install -r requirements_webapp.txt
python app.py
# Open http://127.0.0.1:5000
```

The app shows anomaly scores per file, ROC metrics, score distributions, and
log-mel spectrograms.  It can also start a training run from the browser.

---

## Baseline (upstream)

This project is forked from the official NTT CSLab DCASE baseline:
[nttcslab/dcase2023_task2_baseline_ae](https://github.com/nttcslab/dcase2023_task2_baseline_ae)

The original README with full dataset download instructions is in [README.md](README.md).

---

## Citation

If you use the baseline system, please cite the papers listed in [README.md](README.md#citation).
