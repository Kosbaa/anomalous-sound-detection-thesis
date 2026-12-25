from __future__ import annotations

import base64
import csv
import io
import json
import os
import pickle
import re
import subprocess
import threading
import time
from collections import deque
from pathlib import Path

import numpy as np
from flask import Flask, jsonify, render_template, request, send_from_directory
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support, roc_auc_score

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


APP_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = APP_DIR.parent
TEST_AUDIO_DIR = PROJECT_ROOT / "data" / "dcase2025t2" / "eval_data" / "raw" / "AutoTrash" / "test"
GROUND_TRUTH_CSV = (
    PROJECT_ROOT
    / "datasets"
    / "ground_truth_attributes"
    / "dcase2025t2"
    / "eval_data"
    / "AutoTrash"
    / "attributes_00_test_correspondence.csv"
)
RESULTS_DIR = PROJECT_ROOT / "results" / "eval_data"
SAVED_MODELS_DIR = PROJECT_ROOT / "models" / "saved_model"
LOGS_DIR = PROJECT_ROOT / "logs"
PYTHON_EXE = PROJECT_ROOT / ".venv" / "Scripts" / "python.exe"

MODEL_NAME = "autotrash_cnn_dae_kl"
DATASET_NAME = "DCASE2025T2AutoTrash"
DEFAULT_EXPORT_DIR = "ablation_02_add_balanced"
DEFAULT_SEED = 13711

app = Flask(__name__)

training_state = {
    "process": None,
    "status": "Idle",
    "stdout": deque(maxlen=200),
    "start_time": None,
    "total_epochs": 30,
    "export_dir": "",
    "seed": DEFAULT_SEED,
}
training_lock = threading.Lock()


def json_error(message: str, status: int = 400):
    return jsonify({"success": False, "error": message}), status


def safe_audio_filename(filename: str) -> str | None:
    name = Path(filename).name
    if name != filename or not name.lower().endswith(".wav"):
        return None
    path = TEST_AUDIO_DIR / name
    return name if path.exists() else None


def parse_domain_label(original_name: str | None):
    text = (original_name or "").lower()
    label = None
    domain = None
    if "anomaly" in text:
        label = 1
    elif "normal" in text:
        label = 0
    if "target" in text:
        domain = "target"
    elif "source" in text:
        domain = "source"
    return domain, label


def load_ground_truth():
    mapping = {}
    if not GROUND_TRUTH_CSV.exists():
        return mapping
    with GROUND_TRUTH_CSV.open("r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            anonymized = row.get("target_file_name") or row.get("filename") or row.get("file_name")
            original = row.get("source_file_name") or row.get("original_name") or row.get("original_file_name")
            if not anonymized:
                continue
            domain, label = parse_domain_label(original)
            mapping[Path(anonymized).name] = {
                "original_name": original,
                "domain": domain,
                "label": label,
                "label_name": "anomaly" if label == 1 else "normal" if label == 0 else None,
            }
    return mapping


def list_test_files():
    gt = load_ground_truth()
    files = []
    if TEST_AUDIO_DIR.exists():
        for path in sorted(TEST_AUDIO_DIR.glob("*.wav")):
            meta = gt.get(path.name, {})
            files.append(
                {
                    "filename": path.name,
                    "audio_url": f"/api/audio/{path.name}",
                    "domain": meta.get("domain"),
                    "label": meta.get("label"),
                    "label_name": meta.get("label_name"),
                    "original_name": meta.get("original_name"),
                }
            )
    return files


def normalize_export_dir(export_dir: str | None) -> str:
    value = (export_dir or DEFAULT_EXPORT_DIR).strip()
    return value or DEFAULT_EXPORT_DIR


def result_dir_candidates(export_dir: str):
    export_dir = normalize_export_dir(export_dir)
    candidates = [
        RESULTS_DIR / f"{export_dir}_MSE",
        RESULTS_DIR / export_dir,
    ]
    if export_dir == DEFAULT_EXPORT_DIR:
        candidates.append(RESULTS_DIR / "ablation_02_add_balanced_and_best_model13711")
    if RESULTS_DIR.exists():
        candidates.extend(sorted([p for p in RESULTS_DIR.iterdir() if p.is_dir() and p.name.startswith(export_dir)]))
    seen = set()
    for path in candidates:
        if path in seen:
            continue
        seen.add(path)
        if path.exists():
            yield path


def resolve_result_files(export_dir: str, seed: int):
    anomaly_pattern = f"anomaly_score_{DATASET_NAME}_section_00_test_seed{seed}_Eval.csv"
    decision_pattern = f"decision_result_{DATASET_NAME}_section_00_test_seed{seed}_Eval.csv"
    for run_dir in result_dir_candidates(export_dir):
        anomaly = run_dir / anomaly_pattern
        decision = run_dir / decision_pattern
        if anomaly.exists():
            return run_dir, anomaly, decision if decision.exists() else None
        matches = sorted(run_dir.glob(f"anomaly_score_*seed{seed}_Eval.csv"))
        if matches:
            decision_matches = sorted(run_dir.glob(f"decision_result_*seed{seed}_Eval.csv"))
            return run_dir, matches[0], decision_matches[0] if decision_matches else None
    return None, None, None


def read_two_column_csv(path: Path | None, numeric_type=float):
    values = {}
    if not path or not path.exists():
        return values
    with path.open("r", newline="", encoding="utf-8") as f:
        for row in csv.reader(f):
            if len(row) < 2:
                continue
            try:
                values[Path(row[0].strip()).name] = numeric_type(row[1])
            except (TypeError, ValueError):
                continue
    return values


def saved_model_candidates(export_dir: str):
    export_dir = normalize_export_dir(export_dir)
    candidates = [SAVED_MODELS_DIR / export_dir]
    if export_dir.endswith("_MSE"):
        candidates.append(SAVED_MODELS_DIR / export_dir[:-4])
    if SAVED_MODELS_DIR.exists():
        candidates.extend(sorted([p for p in SAVED_MODELS_DIR.iterdir() if p.is_dir() and p.name.startswith(export_dir)]))
    seen = set()
    for path in candidates:
        if path in seen:
            continue
        seen.add(path)
        if path.exists():
            yield path


def load_threshold(export_dir: str, seed: int, quantile: float = 0.9):
    try:
        from scipy.stats import gamma
    except Exception:
        return None
    filename = f"score_distr_{MODEL_NAME}_{DATASET_NAME}_Eval_seed{seed}.pickle"
    for directory in saved_model_candidates(export_dir):
        path = directory / filename
        if not path.exists():
            continue
        try:
            with path.open("rb") as f:
                params = pickle.load(f)
            if isinstance(params, dict):
                shape = params.get("shape") or params.get("a")
                loc = params.get("loc", 0)
                scale = params.get("scale")
            else:
                shape, loc, scale = params[:3]
            return float(gamma.ppf(q=quantile, a=float(shape), loc=float(loc), scale=float(scale)))
        except Exception:
            continue
    return None


def load_run_data(export_dir: str, seed: int):
    run_dir, anomaly_csv, decision_csv = resolve_result_files(export_dir, seed)
    if not anomaly_csv:
        raise FileNotFoundError(f"No anomaly score CSV found for export_dir '{export_dir}' and seed {seed}.")
    scores = read_two_column_csv(anomaly_csv, float)
    decisions = read_two_column_csv(decision_csv, int) if decision_csv else {}
    threshold = load_threshold(export_dir, seed)
    files = {row["filename"]: row for row in list_test_files()}
    rows = []
    for filename, score in scores.items():
        meta = files.get(filename, {"filename": filename})
        label = meta.get("label")
        decision = decisions.get(filename)
        if decision is None and threshold is not None:
            decision = 1 if score > threshold else 0
        correct = None
        if decision is not None and label is not None:
            correct = int(decision) == int(label)
        rows.append(
            {
                "filename": filename,
                "domain": meta.get("domain"),
                "label": label,
                "label_name": meta.get("label_name"),
                "original_name": meta.get("original_name"),
                "score": float(score),
                "decision": int(decision) if decision is not None else None,
                "decision_name": "anomaly" if decision == 1 else "normal" if decision == 0 else None,
                "correct": correct,
            }
        )
    rows.sort(key=lambda item: item["score"], reverse=True)
    return {
        "rows": rows,
        "threshold": threshold,
        "result_dir": str(run_dir) if run_dir else None,
        "anomaly_csv": str(anomaly_csv) if anomaly_csv else None,
        "decision_csv": str(decision_csv) if decision_csv else None,
        "has_decisions": bool(decisions),
    }


def safe_auc(y_true, y_score, max_fpr=None):
    if len(set(y_true)) < 2:
        return None
    try:
        if max_fpr is None:
            return float(roc_auc_score(y_true, y_score))
        return float(roc_auc_score(y_true, y_score, max_fpr=max_fpr))
    except ValueError:
        return None


def compute_metrics(rows):
    labeled = [r for r in rows if r["label"] is not None]
    decided = [r for r in labeled if r["decision"] is not None]
    metrics = {
        "auc_all": safe_auc([r["label"] for r in labeled], [r["score"] for r in labeled]),
        "pauc": safe_auc([r["label"] for r in labeled], [r["score"] for r in labeled], max_fpr=0.1),
    }
    for domain in ("source", "target"):
        subset = [r for r in labeled if r["domain"] == domain]
        metrics[f"auc_{domain}"] = safe_auc([r["label"] for r in subset], [r["score"] for r in subset])
        decided_subset = [r for r in decided if r["domain"] == domain]
        if decided_subset:
            precision, recall, f1, _ = precision_recall_fscore_support(
                [r["label"] for r in decided_subset],
                [r["decision"] for r in decided_subset],
                average="binary",
                zero_division=0,
            )
            metrics[f"precision_{domain}"] = float(precision)
            metrics[f"recall_{domain}"] = float(recall)
            metrics[f"f1_{domain}"] = float(f1)
        else:
            metrics[f"precision_{domain}"] = None
            metrics[f"recall_{domain}"] = None
            metrics[f"f1_{domain}"] = None
    return metrics


def distribution_data(rows):
    groups = {
        "source_normal": [],
        "source_anomaly": [],
        "target_normal": [],
        "target_anomaly": [],
    }
    for row in rows:
        domain = row.get("domain")
        label = row.get("label")
        if domain in ("source", "target") and label in (0, 1):
            key = f"{domain}_{'anomaly' if label == 1 else 'normal'}"
            groups[key].append(row["score"])
    return groups


def confusion_data(rows):
    data = {}
    for domain in ("source", "target"):
        subset = [r for r in rows if r["domain"] == domain and r["label"] is not None and r["decision"] is not None]
        if not subset:
            data[domain] = {"tn": 0, "fp": 0, "fn": 0, "tp": 0}
            continue
        tn, fp, fn, tp = confusion_matrix(
            [r["label"] for r in subset],
            [r["decision"] for r in subset],
            labels=[0, 1],
        ).ravel()
        data[domain] = {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)}
    return data


def log_mel(y, sr):
    import librosa

    mel = librosa.feature.melspectrogram(
        y=y,
        sr=sr,
        n_mels=128,
        n_fft=1024,
        hop_length=512,
        power=2.0,
    )
    return librosa.power_to_db(mel, ref=np.max)


def spectrogram_png(filename: str, augmented: bool = False):
    import librosa

    path = TEST_AUDIO_DIR / filename
    y, sr = librosa.load(path, sr=None, mono=True)
    if augmented:
        rng = np.random.default_rng(abs(hash(filename)) % (2**32))
        gain = rng.uniform(0.8, 1.2)
        y = y * gain + rng.normal(0.0, 0.03, size=y.shape)
    mel_db = log_mel(y, sr)
    if augmented:
        rng = np.random.default_rng((abs(hash(filename)) + 17) % (2**32))
        if rng.random() < 0.5 and mel_db.shape[1] > 2:
            start = rng.integers(0, max(1, mel_db.shape[1] - 2))
            mel_db[:, start : start + 2] = np.min(mel_db)
        if rng.random() < 0.5 and mel_db.shape[0] > 8:
            start = rng.integers(0, max(1, mel_db.shape[0] - 8))
            mel_db[start : start + 8, :] = np.min(mel_db)

    fig, ax = plt.subplots(figsize=(8, 3.8), dpi=140)
    im = ax.imshow(mel_db, origin="lower", aspect="auto", cmap="magma")
    ax.set_xlabel("Time frames")
    ax.set_ylabel("Mel bins")
    ax.set_title("Augmented log-mel spectrogram" if augmented else "Original log-mel spectrogram")
    cbar = fig.colorbar(im, ax=ax)
    cbar.set_label("Log-mel energy")
    fig.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png", facecolor="#111827")
    plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def find_log_csv(export_dir: str, seed: int):
    direct = LOGS_DIR / export_dir / f"{MODEL_NAME}_{DATASET_NAME}_Eval_seed{seed}" / "log.csv"
    if direct.exists():
        return direct
    matches = sorted(
        LOGS_DIR.glob(f"**/{MODEL_NAME}_{DATASET_NAME}_Eval_seed{seed}/log.csv"),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    for path in matches:
        if export_dir in str(path):
            return path
    return matches[0] if matches else None


def read_losses(export_dir: str, seed: int):
    path = find_log_csv(export_dir, seed)
    if not path:
        return []
    rows = []
    with path.open("r", newline="", encoding="utf-8") as f:
        for idx, row in enumerate(csv.DictReader(f), start=1):
            rows.append(
                {
                    "epoch": idx,
                    "loss": float(row["loss"]) if row.get("loss") else None,
                    "val_loss": float(row["val_loss"]) if row.get("val_loss") else None,
                    "recon_loss": float(row["recon_loss"]) if row.get("recon_loss") else None,
                    "epoch_seconds": float(row["epoch_seconds"]) if row.get("epoch_seconds") else None,
                }
            )
    return rows


def training_reader(proc):
    for line in iter(proc.stdout.readline, ""):
        if not line:
            break
        with training_lock:
            training_state["stdout"].append(line.rstrip())
    proc.stdout.close()
    return_code = proc.wait()
    with training_lock:
        if training_state["status"] == "Stopped":
            return
        training_state["status"] = "Complete" if return_code == 0 else "Failed"
        training_state["process"] = None


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/test/files")
def api_test_files():
    files = list_test_files()
    return jsonify(
        {
            "success": True,
            "files": files,
            "count": len(files),
            "ground_truth_csv": str(GROUND_TRUTH_CSV) if GROUND_TRUTH_CSV.exists() else None,
            "test_audio_dir": str(TEST_AUDIO_DIR),
            "warning": None if GROUND_TRUTH_CSV.exists() else "Ground truth CSV was not found.",
        }
    )


@app.route("/api/audio/<path:filename>")
def api_audio(filename):
    safe = safe_audio_filename(filename)
    if not safe:
        return json_error("Audio file not found.", 404)
    return send_from_directory(TEST_AUDIO_DIR, safe, mimetype="audio/wav", as_attachment=False)


@app.route("/api/spectrogram/<path:filename>")
def api_spectrogram(filename):
    safe = safe_audio_filename(filename)
    if not safe:
        return json_error("Audio file not found.", 404)
    try:
        return jsonify({"success": True, "image_base64": spectrogram_png(safe, augmented=False)})
    except Exception as exc:
        return json_error(str(exc), 500)


@app.route("/api/spectrogram_augmented/<path:filename>")
def api_spectrogram_augmented(filename):
    safe = safe_audio_filename(filename)
    if not safe:
        return json_error("Audio file not found.", 404)
    try:
        return jsonify({"success": True, "image_base64": spectrogram_png(safe, augmented=True)})
    except Exception as exc:
        return json_error(str(exc), 500)


@app.route("/api/runs")
def api_runs():
    runs = []
    if RESULTS_DIR.exists():
        for directory in sorted([p for p in RESULTS_DIR.iterdir() if p.is_dir()]):
            seeds = sorted(
                {
                    int(match.group(1))
                    for path in directory.glob("anomaly_score_*seed*_Eval.csv")
                    for match in [re.search(r"seed(\d+)_Eval", path.name)]
                    if match
                }
            )
            export_dir = directory.name[:-4] if directory.name.endswith("_MSE") else directory.name
            runs.append({"export_dir": export_dir, "folder_name": directory.name, "seeds": seeds})
    return jsonify({"success": True, "runs": runs})


@app.route("/api/test/selected", methods=["POST"])
def api_test_selected():
    payload = request.get_json(silent=True) or {}
    filenames = [Path(name).name for name in payload.get("filenames", [])]
    export_dir = normalize_export_dir(payload.get("export_dir"))
    seed = int(payload.get("seed") or DEFAULT_SEED)
    if not filenames:
        return json_error("Select at least one file.")
    try:
        run = load_run_data(export_dir, seed)
    except Exception as exc:
        return json_error(str(exc), 404)
    selected = [row for row in run["rows"] if row["filename"] in set(filenames)]
    missing = sorted(set(filenames) - {row["filename"] for row in selected})
    return jsonify(
        {
            "success": True,
            "rows": selected,
            "missing": missing,
            "threshold": run["threshold"],
            "result_dir": run["result_dir"],
            "anomaly_csv": run["anomaly_csv"],
            "decision_csv": run["decision_csv"],
        }
    )


@app.route("/api/test/batch", methods=["POST"])
def api_test_batch():
    payload = request.get_json(silent=True) or {}
    export_dir = normalize_export_dir(payload.get("export_dir"))
    seed = int(payload.get("seed") or DEFAULT_SEED)
    try:
        run = load_run_data(export_dir, seed)
    except Exception as exc:
        return json_error(str(exc), 404)
    rows = run["rows"]
    return jsonify(
        {
            "success": True,
            "metrics": compute_metrics(rows),
            "distribution": distribution_data(rows),
            "confusion": confusion_data(rows),
            "rows": rows,
            "threshold": run["threshold"],
            "result_dir": run["result_dir"],
            "anomaly_csv": run["anomaly_csv"],
            "decision_csv": run["decision_csv"],
        }
    )


@app.route("/api/training/start", methods=["POST"])
def api_training_start():
    payload = request.get_json(silent=True) or {}
    with training_lock:
        proc = training_state.get("process")
        if proc is not None and proc.poll() is None:
            return json_error("Training is already running.", 409)

        export_dir = normalize_export_dir(payload.get("export_dir") or "ablation_02_add_balanced_web")
        seed = int(payload.get("seed") or DEFAULT_SEED)
        epochs = int(payload.get("autotrash_epochs") or 30)
        args = [
            str(PYTHON_EXE),
            "train.py",
            "--model",
            MODEL_NAME,
            "--dataset",
            DATASET_NAME,
            "--eval",
            "--score",
            "MSE",
            "--mono=True",
            "--use_cuda",
            "True",
            "--export_dir",
            export_dir,
            "--seed",
            str(seed),
            "--autotrash_epochs",
            str(epochs),
            "--autotrash_batch_size",
            str(int(payload.get("autotrash_batch_size") or 512)),
            "--autotrash_use_denoising",
            str(bool(payload.get("autotrash_use_denoising", True))),
            "--autotrash_use_augmentation",
            str(bool(payload.get("autotrash_use_augmentation", True))),
            "--autotrash_use_balanced_recon",
            str(bool(payload.get("autotrash_use_balanced_recon", True))),
            "--autotrash_use_kl",
            str(bool(payload.get("autotrash_use_kl", False))),
            "--autotrash_use_supplemental_clean",
            str(bool(payload.get("autotrash_use_supplemental_clean", False))),
            "--autotrash_use_supplemental_noise",
            str(bool(payload.get("autotrash_use_supplemental_noise", False))),
            "--autotrash_latent_dim",
            str(int(payload.get("autotrash_latent_dim") or 32)),
            "--autotrash_skip_scale",
            str(float(payload.get("autotrash_skip_scale") or 0.5)),
            "--autotrash_grad_clip",
            str(float(payload.get("autotrash_grad_clip") or 5.0)),
            "--decision_threshold",
            str(float(payload.get("decision_threshold") or 0.9)),
        ]
        if not PYTHON_EXE.exists():
            return json_error(f"Python executable not found: {PYTHON_EXE}", 500)
        try:
            proc = subprocess.Popen(
                args,
                cwd=PROJECT_ROOT,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
                creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
            )
        except Exception as exc:
            return json_error(str(exc), 500)

        training_state.update(
            {
                "process": proc,
                "status": "Running",
                "stdout": deque(maxlen=200),
                "start_time": time.time(),
                "total_epochs": epochs,
                "export_dir": export_dir,
                "seed": seed,
            }
        )
        thread = threading.Thread(target=training_reader, args=(proc,), daemon=True)
        thread.start()
    return jsonify({"success": True, "status": "Running"})


@app.route("/api/training/stop", methods=["POST"])
def api_training_stop():
    with training_lock:
        proc = training_state.get("process")
        if proc is None or proc.poll() is not None:
            training_state["status"] = "Idle"
            training_state["process"] = None
            return jsonify({"success": True, "status": "Idle"})
        training_state["status"] = "Stopped"
        proc.terminate()
        training_state["process"] = None
    return jsonify({"success": True, "status": "Stopped"})


@app.route("/api/training/progress")
def api_training_progress():
    with training_lock:
        export_dir = training_state.get("export_dir") or request.args.get("export_dir") or "ablation_02_add_balanced_web"
        seed = int(training_state.get("seed") or request.args.get("seed") or DEFAULT_SEED)
        status = training_state["status"]
        total_epochs = int(training_state.get("total_epochs") or 30)
        start_time = training_state.get("start_time")
    losses = read_losses(export_dir, seed)
    epoch = len(losses)
    eta_seconds = None
    if status == "Running" and start_time and epoch > 0 and total_epochs > epoch:
        avg = (time.time() - start_time) / epoch
        eta_seconds = int(avg * (total_epochs - epoch))
    return jsonify(
        {
            "success": True,
            "status": status,
            "epoch": epoch,
            "total_epochs": total_epochs,
            "losses": losses,
            "eta_seconds": eta_seconds,
        }
    )


@app.route("/api/training/log")
def api_training_log():
    with training_lock:
        lines = list(training_state["stdout"])[-50:]
    return jsonify({"success": True, "lines": lines})


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
