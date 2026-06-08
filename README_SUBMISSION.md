# DCASE 2025 Task 2 AutoTrash Anomalous Sound Detection

This repository contains a PyTorch implementation for anomalous sound detection on
the DCASE 2025 Task 2 AutoTrash evaluation dataset. It extends the official
DCASE baseline autoencoder with an AutoTrash-specific compact CNN denoising
autoencoder and balanced source/target reconstruction loss.

The main submitted system is `autotrash_cnn_dae_kl` using MSE reconstruction
scoring. The reproducible final ablation configuration used in this repository is
stored under `ablation_02_add_balanced`.

## Repository Structure

```text
baseline.yaml                         Default parameters and AutoTrash options
train.py                              Main train/test entrypoint
common.py                             Argument parsing and YAML loading

datasets/
  datasets.py                         DataLoader construction and train/valid split
  dcase_dcase202x_t2_loader.py        DCASE dataset loader and feature cache handling
  loader_common.py                    WAV loading and log-mel feature extraction
  download_path_2025.yaml             DCASE 2025 dataset download URLs

networks/
  models.py                           Model registry
  base_model.py                       Common model paths, logs, checkpoints, thresholds
  dcase2023t2_ae/                     Original baseline dense autoencoder
  autotrash_cnn_dae_kl/               Implemented AutoTrash CNN DAE model

models/
  checkpoint/                         Saved checkpoints and args.json files
  saved_model/                        Saved PyTorch state_dict files

results/
  eval_data/                          Evaluation anomaly-score and decision CSVs

logs/                                 Training logs and loss plots
tools/                                Plotting and result utilities
```

## Dataset

This project expects the DCASE 2025 Task 2 AutoTrash evaluation data in:

```text
data/dcase2025t2/eval_data/raw/AutoTrash/
  train/
  test/
  supplemental/
  attributes_00.csv
```

The local AutoTrash data used in this repository has:

```text
Training clips:      1000 total
  source normal:      990
  target normal:       10
Evaluation clips:     200
Supplemental clips:   100
Sampling rate:      16000 Hz
Clip length:            6 seconds
Channels:               1 mono
```

Evaluation labels and source/target domain labels are not visible from the
official evaluation filenames, so the normal/anomaly split and source/target
split for the evaluation set are not known locally.

DCASE 2025 Task 2 dataset URLs are listed in:

```text
datasets/download_path_2025.yaml
```

For AutoTrash evaluation mode, the relevant Zenodo records are:

```text
Additional training data: https://zenodo.org/records/15392814
Evaluation test data:    https://zenodo.org/records/15519362
```

## Environment

Install the Python dependencies with:

```bash
pip install -r requirements.txt
```

The code uses PyTorch, librosa, numpy, scipy, scikit-learn, pandas, matplotlib,
and tqdm. CUDA is used when available and `--use_cuda` is true.

## Feature Extraction

Audio is converted to log-mel spectrogram patches in:

```text
datasets/loader_common.py
```

The ablation 02 AutoTrash frontend is:

```text
n_mels:           128
frames:            32
frame_hop_length:   1
n_fft:           1024
hop_length:       512
power:            2.0
fmin:             0.0
fmax:            None
win_length:      None
```

Each model input patch has:

```text
128 mel bins x 32 frames = 4096 features
```

Inside the CNN DAE, the flattened vector is reshaped to:

```text
(batch, 1, 128, 32)
```

Processed feature caches are written under:

```text
data/dcase2025t2/eval_data/processed/AutoTrash/
```

## Model

The implemented AutoTrash model is defined in:

```text
networks/autotrash_cnn_dae_kl/network.py
networks/autotrash_cnn_dae_kl/autotrash_cnn_dae_kl.py
```

Architecture summary:

```text
Input image: (batch, 1, 128, 32)

Encoder:
  ConvBlock(1 -> 8)
  MaxPool2d
  ConvBlock(8 -> 16)
  MaxPool2d
  ConvBlock(16 -> 32)
  MaxPool2d
  ConvBlock(32 -> 32)

Latent:
  fc_mu:     bottleneck -> 32
  fc_logvar: bottleneck -> 32
  latent_dim = 32

Decoder:
  fc_decode: 32 -> bottleneck
  UpBlock(32 + skip3 -> 16)
  UpBlock(16 + skip2 -> 8)
  UpBlock(8 + skip1 -> 8)
  Conv2d(8 -> 1)
```

Skip connections are enabled. They are narrowed by 1x1 convolutions and scaled
by `autotrash_skip_scale = 0.5` before fusion. The activation function inside
the convolution blocks is ReLU.

Parameter count for the ablation 02 model:

```text
Trainable parameters: 254,833
Saved model size:     about 1.02 MiB
```

## Training Objective

The model uses reconstruction-error training. For ablation 02:

```text
MSE reconstruction loss: enabled
Denoising target:        enabled
Augmentation:            enabled
Balanced source/target reconstruction: enabled
KL regularization:       disabled
Supplemental clean data: disabled
Supplemental noise:      disabled
```

The balanced reconstruction loss computes source and target reconstruction
losses separately and averages them when both domains are present:

```text
loss = 0.5 * source_reconstruction_loss + 0.5 * target_reconstruction_loss
```

Implementation locations:

```text
Augmentation:        networks/autotrash_cnn_dae_kl/autotrash_cnn_dae_kl.py
Balanced loss:       networks/autotrash_cnn_dae_kl/autotrash_cnn_dae_kl.py
Training loop:       networks/autotrash_cnn_dae_kl/autotrash_cnn_dae_kl.py
Threshold fitting:   networks/base_model.py
```

## Ablation 02 Configuration

The exact saved run arguments are in:

```text
models/checkpoint/ablation_02_add_balanced/
  autotrash_cnn_dae_kl_DCASE2025T2AutoTrash_Eval_seed13711/
    args.json
```

Important values:

```text
model:                         autotrash_cnn_dae_kl
dataset:                       DCASE2025T2AutoTrash
score:                         MSE
seed:                          13711
export_dir:                    ablation_02_add_balanced
epochs:                        30
batch_size:                    512
learning_rate:                 0.001
validation_split:              0.1
decision_threshold quantile:   0.9
max_fpr:                       0.1

autotrash_latent_dim:          32
autotrash_skip_scale:          0.5
autotrash_use_denoising:       True
autotrash_use_augmentation:    True
autotrash_use_balanced_recon:  True
autotrash_use_kl:              False
autotrash_grad_clip:           5.0
```

Augmentation settings:

```text
Gaussian std:                  0.03
Gain range:                    0.8 to 1.2
Time mask width:               up to 2 frames
Time mask probability:         0.5
Frequency mask width:          up to 8 mel bins
Frequency mask probability:    0.5
```

## Reproducing Training and Evaluation

From the repository root, run:

```bash
python train.py \
  --model autotrash_cnn_dae_kl \
  --dataset DCASE2025T2AutoTrash \
  --eval \
  --score MSE \
  --seed 13711 \
  --export_dir ablation_02_add_balanced
```

`train.py` runs both training and testing unless `--train_only` or `--test_only`
is supplied.

To evaluate from an already trained model:

```bash
python train.py \
  --model autotrash_cnn_dae_kl \
  --dataset DCASE2025T2AutoTrash \
  --eval \
  --score MSE \
  --seed 13711 \
  --export_dir ablation_02_add_balanced \
  --test_only
```

The code will load:

```text
models/saved_model/ablation_02_add_balanced/
  autotrash_cnn_dae_kl_DCASE2025T2AutoTrash_Eval_seed13711.pth
```

## Outputs

Training logs:

```text
logs/ablation_02_add_balanced/
  autotrash_cnn_dae_kl_DCASE2025T2AutoTrash_Eval_seed13711/
    log.csv
    log.png
```

Saved model and checkpoint:

```text
models/saved_model/ablation_02_add_balanced/
  autotrash_cnn_dae_kl_DCASE2025T2AutoTrash_Eval_seed13711.pth
  score_distr_autotrash_cnn_dae_kl_DCASE2025T2AutoTrash_Eval_seed13711.pickle

models/checkpoint/ablation_02_add_balanced/
  autotrash_cnn_dae_kl_DCASE2025T2AutoTrash_Eval_seed13711/
    args.json
    checkpoint.tar
```

Evaluation output CSVs:

```text
results/eval_data/ablation_02_add_balanced_and_best_model13711/
  anomaly_score_DCASE2025T2AutoTrash_section_00_test_seed13711_Eval.csv
  decision_result_DCASE2025T2AutoTrash_section_00_test_seed13711_Eval.csv
```

Depending on the exact run/export directory, equivalent outputs may also appear
under an `_MSE` suffix directory in `results/eval_data/`.

## Anomaly Score and Decision Rule

During testing, each WAV file is split into log-mel patches. The model computes
patch-level MSE reconstruction errors, then averages all patch errors for a
single clip:

```text
clip_score = mean(patch_reconstruction_errors)
```

The decision threshold is fitted from validation clip scores using a gamma
distribution. A clip is marked anomalous when:

```text
clip_score > decision_threshold
```

The threshold quantile is controlled by:

```text
--decision_threshold: 0.9
```

## Included Visual Artifacts

Generated example log-mel visualization:

```text
results/figures/autotrash_logmel_before_after_mask_noise_aug.png
```

This figure shows one AutoTrash log-mel patch before and after masking/noise
augmentation.

## Notes

- `baseline.yaml` still defaults to `DCASE2023T2-AE`; pass
  `--model autotrash_cnn_dae_kl` to use the implemented CNN DAE.
- The AutoTrash options in `baseline.yaml` are consumed only by
  `autotrash_cnn_dae_kl`.
- Evaluation labels for the official DCASE evaluation set are hidden, so local
  evaluation CSVs contain anomaly scores and binary decisions but not official
  AUC/F1 metrics for the hidden test set.
- The original baseline documentation remains in `README.md` and
  `README_legacy.md`.
