# AutoTrash Web App

This folder contains a local Flask web application for demonstrating AutoTrash anomalous sound detection on the DCASE 2025 Task 2 evaluation files.

The app provides two pages:

- Testing: inspect selected WAV files, play audio, view original and augmented log-mel spectrogram previews, look up anomaly scores and decisions from existing CSV outputs, and run a full 200-file batch evaluation.
- Training: configure the final clean AutoTrash model settings and start or stop a local `train.py` subprocess from the browser.

## Files Created

- `webapp/app.py`
- `webapp/templates/index.html`
- `webapp/static/style.css`
- `webapp/static/app.js`
- `webapp/requirements_webapp.txt`
- `webapp/README_WEBAPP.md`

## Install Requirements

From the project root:

```powershell
.venv\Scripts\python -m pip install -r webapp\requirements_webapp.txt
```

Do not reinstall Torch from this requirements file. Torch is intentionally omitted because it is already part of the project environment.

## Launch

From the project root:

```powershell
.venv\Scripts\python webapp\app.py
```

Then open:

```text
http://localhost:5000
```

## Detected Paths

- Test audio folder: `data/dcase2025t2/eval_data/raw/AutoTrash/test/`
- Ground truth CSV: `datasets/ground_truth_attributes/dcase2025t2/eval_data/AutoTrash/attributes_00_test_correspondence.csv`
- Results folder: `results/eval_data/`
- Saved models folder: `models/saved_model/`

The selected ground truth CSV has 200 AutoTrash test mappings from anonymized names such as `section_00_0000.wav` to original filenames containing `source` or `target` and `normal` or `anomaly`.

## Result Run Resolution

The UI default export directory is:

```text
ablation_02_add_balanced
```

The backend first looks for:

```text
results/eval_data/ablation_02_add_balanced_MSE/
```

If that folder is not present, it falls back to the locally detected final result folder:

```text
results/eval_data/ablation_02_add_balanced_and_best_model13711/
```

For seed `13711`, the expected files are:

- `anomaly_score_DCASE2025T2AutoTrash_section_00_test_seed13711_Eval.csv`
- `decision_result_DCASE2025T2AutoTrash_section_00_test_seed13711_Eval.csv`

## Metric Logic

The web app does not compute or display the DCASE official score.

It displays:

- AUC all
- AUC source
- AUC target
- pAUC
- precision source / target
- recall source / target
- F1 source / target

AUC and pAUC use raw anomaly scores and are threshold-independent. Precision, recall, F1, and confusion counts use binary decisions from the decision CSV when available. If a decision CSV is missing, the backend tries to infer decisions from the gamma score distribution threshold.

The source and target metrics use standard filtering by the parsed domain string from the ground truth correspondence CSV. This is intentionally transparent and may differ from any additional aggregation used by the official DCASE evaluator.

## Threshold Handling

When available, the backend loads:

```text
models/saved_model/{export_dir}/score_distr_autotrash_cnn_dae_kl_DCASE2025T2AutoTrash_Eval_seed{seed}.pickle
```

It computes the gamma threshold with `scipy.stats.gamma.ppf(q=0.9, a=shape, loc=loc, scale=scale)`.

If the threshold pickle is unavailable, the app still displays scores and decisions from CSVs, but charts omit the threshold line.

## Known Limitations

- Selected-file testing uses existing anomaly score CSVs for speed rather than loading the PyTorch model live.
- The augmentation preview is illustrative. It applies the final model augmentation settings for visualization and does not affect testing.
- Training is only started when the browser button is clicked. The web app implementation does not run training automatically.
- The live loss chart reads `log.csv` under `logs/` and updates as that file is written by `train.py`.
- If the ground truth CSV is missing, file browsing still works but correctness metrics are unavailable.
