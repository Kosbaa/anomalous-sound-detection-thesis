const state = {
  files: [],
  selected: new Set(),
  activeFile: null,
  charts: {},
  batchRows: [],
  batchSort: { key: "score", dir: "desc" },
  trainingPoll: null
};

Chart.defaults.color = "#cbd5e1";
Chart.defaults.borderColor = "rgba(148, 163, 184, 0.22)";
Chart.defaults.font.family = "Inter, Segoe UI, system-ui, sans-serif";

const $ = (id) => document.getElementById(id);

function showError(id, message) {
  const el = $(id);
  if (!el) return;
  if (!message) {
    el.classList.add("d-none");
    el.textContent = "";
    return;
  }
  el.textContent = message;
  el.classList.remove("d-none");
}

async function api(url, options = {}) {
  const response = await fetch(url, {
    headers: { "Content-Type": "application/json" },
    ...options
  });
  const data = await response.json();
  if (!data.success) {
    throw new Error(data.error || "Request failed.");
  }
  return data;
}

function fmt(value, digits = 4) {
  if (value === null || value === undefined || Number.isNaN(value)) return "N/A";
  return Number(value).toFixed(digits);
}

function badge(text, kind) {
  const cls = kind === "anomaly" ? "badge-anomaly" : kind === "normal" ? "badge-normal" : kind === "domain" ? "badge-domain" : "badge-unknown";
  return `<span class="badge ${cls}">${text || "UNKNOWN"}</span>`;
}

function labelBadge(row) {
  return badge(row.label_name ? row.label_name.toUpperCase() : "UNKNOWN", row.label_name);
}

function decisionBadge(row) {
  return badge(row.decision_name ? row.decision_name.toUpperCase() : "N/A", row.decision_name);
}

function correctText(row) {
  if (row.correct === true) return `<span class="badge badge-normal">CORRECT</span>`;
  if (row.correct === false) return `<span class="badge badge-anomaly">WRONG</span>`;
  return `<span class="badge badge-unknown">N/A</span>`;
}

function renderFiles() {
  const query = $("fileSearch").value.trim().toLowerCase();
  const tbody = $("filesTableBody");
  const filtered = state.files.filter((file) => {
    const text = `${file.filename} ${file.domain || ""} ${file.label_name || ""} ${file.original_name || ""}`.toLowerCase();
    return text.includes(query);
  });
  tbody.innerHTML = filtered.map((file) => {
    const checked = state.selected.has(file.filename) ? "checked" : "";
    const selected = state.activeFile === file.filename ? "selected-row" : "";
    return `
      <tr class="${selected}" data-file="${file.filename}">
        <td><input class="form-check-input file-check" type="checkbox" data-file="${file.filename}" ${checked}></td>
        <td class="mono">${file.filename}</td>
        <td>${badge((file.domain || "unknown").toUpperCase(), "domain")}</td>
        <td>${labelBadge(file)}</td>
      </tr>
    `;
  }).join("");
}

async function loadFiles() {
  showError("filesError", "");
  try {
    const data = await api("/api/test/files");
    state.files = data.files;
    $("fileCountText").textContent = `${data.count} files detected`;
    if (data.warning) showError("filesError", data.warning);
    renderFiles();
  } catch (err) {
    showError("filesError", err.message);
  }
}

async function setActiveFile(filename) {
  state.activeFile = filename;
  state.selected.add(filename);
  renderFiles();
  $("activeFileText").textContent = filename;
  $("audioPlayer").src = `/api/audio/${encodeURIComponent(filename)}`;
  $("augmentationBtn").disabled = false;
  await loadSpectrogram(filename, false);
}

async function loadSpectrogram(filename, augmented) {
  showError("spectrogramError", "");
  const img = $("spectrogramImage");
  img.style.display = "none";
  img.removeAttribute("src");
  try {
    const endpoint = augmented ? "/api/spectrogram_augmented/" : "/api/spectrogram/";
    const data = await api(endpoint + encodeURIComponent(filename));
    img.src = `data:image/png;base64,${data.image_base64}`;
    img.style.display = "block";
  } catch (err) {
    showError("spectrogramError", err.message);
  }
}

function chart(id, config) {
  if (state.charts[id]) state.charts[id].destroy();
  state.charts[id] = new Chart($(id), config);
}

function selectedPayload() {
  return {
    filenames: Array.from(state.selected),
    export_dir: $("selectedExportDir").value,
    seed: Number($("selectedSeed").value)
  };
}

async function runSelectedTest() {
  showError("selectedError", "");
  try {
    const data = await api("/api/test/selected", {
      method: "POST",
      body: JSON.stringify(selectedPayload())
    });
    $("selectedRunMeta").textContent = `Scores: ${data.anomaly_csv || "N/A"} | Decisions: ${data.decision_csv || "N/A"} | Threshold: ${fmt(data.threshold)}`;
    renderSelectedResults(data.rows, data.threshold);
  } catch (err) {
    showError("selectedError", err.message);
  }
}

function renderSelectedResults(rows, threshold) {
  const tbody = $("selectedResultsBody");
  tbody.innerHTML = rows.map((row) => `
    <tr class="${row.correct === false ? "wrong-row" : ""}">
      <td class="mono">${row.filename}</td>
      <td>${badge((row.domain || "unknown").toUpperCase(), "domain")}</td>
      <td>${labelBadge(row)}</td>
      <td>${fmt(row.score)}</td>
      <td>${decisionBadge(row)}</td>
      <td>${correctText(row)}</td>
    </tr>
  `).join("");

  if (rows.length === 1) {
    const row = rows[0];
    $("singleResultBox").innerHTML = `
      <div class="w-100">
        <div class="d-flex align-items-center justify-content-between gap-2 mb-2">
          <span class="mono">${row.filename}</span>
          ${correctText(row)}
        </div>
        <div class="score-value">${fmt(row.score)}</div>
        <div class="d-flex gap-2 mt-2">${decisionBadge(row)} ${labelBadge(row)}</div>
      </div>
    `;
    renderGauge(row.score, threshold);
  } else {
    $("singleResultBox").innerHTML = `<div>${rows.length} files tested.</div>`;
    renderGauge(null, threshold);
  }
  renderSelectedScoreChart(rows, threshold);
}

function renderGauge(score, threshold) {
  if (score === null || score === undefined) {
    chart("selectedGaugeChart", { type: "doughnut", data: { labels: ["No data"], datasets: [{ data: [1], backgroundColor: ["#293247"] }] }, options: { plugins: { legend: { display: false } } } });
    return;
  }
  const scaleMax = threshold ? Math.max(threshold * 1.5, score * 1.15) : Math.max(score * 1.3, 1);
  const clamped = Math.min(score, scaleMax);
  chart("selectedGaugeChart", {
    type: "doughnut",
    data: {
      labels: ["Score", "Remaining"],
      datasets: [{ data: [clamped, Math.max(scaleMax - clamped, 0.001)], backgroundColor: [score > (threshold || Infinity) ? "#ef4444" : "#22c55e", "#293247"], borderWidth: 0 }]
    },
    options: {
      cutout: "72%",
      circumference: 180,
      rotation: 270,
      plugins: { legend: { display: false }, tooltip: { enabled: false } }
    }
  });
}

function renderSelectedScoreChart(rows, threshold) {
  const sorted = [...rows].sort((a, b) => b.score - a.score);
  const labels = sorted.map((r) => r.filename);
  const datasets = [{
    label: "Anomaly score",
    data: sorted.map((r) => r.score),
    backgroundColor: sorted.map((r) => r.decision === 1 ? "rgba(239,68,68,0.75)" : "rgba(34,197,94,0.75)")
  }];
  if (threshold !== null && threshold !== undefined) {
    datasets.push({ type: "line", label: "Threshold", data: labels.map(() => threshold), borderColor: "#f59e0b", pointRadius: 0, borderWidth: 2 });
  }
  chart("selectedScoreChart", {
    type: "bar",
    data: { labels, datasets },
    options: { responsive: true, scales: { x: { ticks: { maxRotation: 60, minRotation: 45 } }, y: { beginAtZero: true } } }
  });
}

async function runBatch() {
  showError("batchError", "");
  try {
    const data = await api("/api/test/batch", {
      method: "POST",
      body: JSON.stringify({ export_dir: $("batchExportDir").value, seed: Number($("batchSeed").value) })
    });
    state.batchRows = data.rows;
    $("batchRunMeta").textContent = `Rows: ${data.rows.length} | Scores: ${data.anomaly_csv || "N/A"} | Decisions: ${data.decision_csv || "N/A"} | Threshold: ${fmt(data.threshold)}`;
    renderMetrics(data.metrics);
    renderDistribution(data.distribution, data.threshold);
    renderAucChart(data.metrics);
    renderConfusion(data.confusion);
    renderBatchTable();
  } catch (err) {
    showError("batchError", err.message);
  }
}

function renderMetrics(metrics) {
  const items = [
    ["AUC all", metrics.auc_all],
    ["AUC source", metrics.auc_source],
    ["AUC target", metrics.auc_target],
    ["pAUC", metrics.pauc],
    ["Precision source", metrics.precision_source],
    ["Precision target", metrics.precision_target],
    ["Recall source", metrics.recall_source],
    ["Recall target", metrics.recall_target],
    ["F1 source", metrics.f1_source],
    ["F1 target", metrics.f1_target]
  ];
  $("metricsGrid").innerHTML = items.map(([name, value]) => `
    <div class="metric-card"><span>${name}</span><strong>${fmt(value, 3)}</strong></div>
  `).join("");
}

function histogram(values, min, max, bins = 18) {
  const counts = Array(bins).fill(0);
  const width = (max - min) / bins || 1;
  values.forEach((value) => {
    const idx = Math.max(0, Math.min(bins - 1, Math.floor((value - min) / width)));
    counts[idx] += 1;
  });
  return counts;
}

function renderDistribution(dist, threshold) {
  const all = Object.values(dist).flat();
  const min = all.length ? Math.min(...all) : 0;
  const max = all.length ? Math.max(...all) : 1;
  const bins = 18;
  const width = (max - min) / bins || 1;
  const labels = Array.from({ length: bins }, (_, i) => (min + width * (i + 0.5)).toFixed(2));
  const datasets = [
    ["source normal", dist.source_normal, "#22c55e"],
    ["source anomaly", dist.source_anomaly, "#ef4444"],
    ["target normal", dist.target_normal, "#38bdf8"],
    ["target anomaly", dist.target_anomaly, "#f59e0b"]
  ].map(([label, values, color]) => ({ label, data: histogram(values, min, max, bins), backgroundColor: color, borderWidth: 0 }));
  if (threshold !== null && threshold !== undefined) {
    const thresholdBin = Math.max(0, Math.min(bins - 1, Math.floor((threshold - min) / width)));
    datasets.push({ type: "line", label: "Threshold", data: labels.map((_, i) => i === thresholdBin ? Math.max(...datasets.flatMap((d) => d.data), 1) : null), borderColor: "#f8fafc", pointRadius: 3, spanGaps: false });
  }
  chart("distributionChart", { type: "bar", data: { labels, datasets }, options: { scales: { x: { stacked: false }, y: { beginAtZero: true } } } });
}

function renderAucChart(metrics) {
  chart("aucChart", {
    type: "bar",
    data: {
      labels: ["AUC all", "Source", "Target", "pAUC"],
      datasets: [{ label: "Metric", data: [metrics.auc_all, metrics.auc_source, metrics.auc_target, metrics.pauc], backgroundColor: ["#22c55e", "#38bdf8", "#f59e0b", "#a78bfa"] }]
    },
    options: { plugins: { legend: { display: false } }, scales: { y: { min: 0, max: 1 } } }
  });
}

function renderConfusion(confusion) {
  chart("confusionChart", {
    type: "bar",
    data: {
      labels: ["Source", "Target"],
      datasets: [
        { label: "TP", data: [confusion.source.tp, confusion.target.tp], backgroundColor: "#22c55e" },
        { label: "FP", data: [confusion.source.fp, confusion.target.fp], backgroundColor: "#ef4444" },
        { label: "TN", data: [confusion.source.tn, confusion.target.tn], backgroundColor: "#38bdf8" },
        { label: "FN", data: [confusion.source.fn, confusion.target.fn], backgroundColor: "#f59e0b" }
      ]
    },
    options: { scales: { x: { stacked: true }, y: { stacked: true, beginAtZero: true } } }
  });
}

function renderBatchTable() {
  const { key, dir } = state.batchSort;
  const rows = [...state.batchRows].sort((a, b) => {
    const av = a[key] ?? "";
    const bv = b[key] ?? "";
    const result = typeof av === "number" && typeof bv === "number" ? av - bv : String(av).localeCompare(String(bv));
    return dir === "asc" ? result : -result;
  });
  $("batchResultsBody").innerHTML = rows.map((row) => `
    <tr class="${row.correct === false ? "wrong-row" : ""}">
      <td class="mono">${row.filename}</td>
      <td>${badge((row.domain || "unknown").toUpperCase(), "domain")}</td>
      <td>${labelBadge(row)}</td>
      <td>${fmt(row.score)}</td>
      <td>${decisionBadge(row)}</td>
      <td>${correctText(row)}</td>
    </tr>
  `).join("");
}

function trainingConfig() {
  const form = $("trainingForm");
  const data = {};
  new FormData(form).forEach((value, key) => {
    data[key] = value;
  });
  form.querySelectorAll("input[type=checkbox]").forEach((input) => {
    data[input.name] = input.checked;
  });
  ["seed", "autotrash_epochs", "autotrash_batch_size", "autotrash_latent_dim"].forEach((key) => data[key] = Number(data[key]));
  ["autotrash_skip_scale", "autotrash_grad_clip", "decision_threshold"].forEach((key) => data[key] = Number(data[key]));
  return data;
}

async function startTraining() {
  showError("trainingError", "");
  try {
    await api("/api/training/start", { method: "POST", body: JSON.stringify(trainingConfig()) });
    startTrainingPoll();
  } catch (err) {
    showError("trainingError", err.message);
  }
}

async function stopTraining() {
  showError("trainingError", "");
  try {
    await api("/api/training/stop", { method: "POST", body: "{}" });
    await refreshTraining();
  } catch (err) {
    showError("trainingError", err.message);
  }
}

function startTrainingPoll() {
  if (state.trainingPoll) clearInterval(state.trainingPoll);
  refreshTraining();
  state.trainingPoll = setInterval(refreshTraining, 3000);
}

async function refreshTraining() {
  try {
    const [progress, log] = await Promise.all([api("/api/training/progress"), api("/api/training/log")]);
    $("trainingStatus").textContent = progress.status;
    $("epochText").textContent = `${progress.epoch} / ${progress.total_epochs}`;
    const percent = progress.total_epochs ? Math.min(100, (progress.epoch / progress.total_epochs) * 100) : 0;
    $("trainingProgressBar").style.width = `${percent}%`;
    $("etaText").textContent = progress.eta_seconds === null || progress.eta_seconds === undefined ? "ETA unavailable" : `ETA ${Math.ceil(progress.eta_seconds / 60)} min`;
    $("trainingLog").textContent = log.lines.join("\n");
    renderLossChart(progress.losses);
    if (progress.status !== "Running" && state.trainingPoll) {
      clearInterval(state.trainingPoll);
      state.trainingPoll = null;
    }
  } catch (err) {
    showError("trainingError", err.message);
  }
}

function renderLossChart(losses) {
  chart("lossChart", {
    type: "line",
    data: {
      labels: losses.map((row) => row.epoch),
      datasets: [
        { label: "total loss", data: losses.map((row) => row.loss), borderColor: "#22c55e", tension: 0.25, pointRadius: 1 },
        { label: "validation loss", data: losses.map((row) => row.val_loss), borderColor: "#38bdf8", tension: 0.25, pointRadius: 1 },
        { label: "reconstruction loss", data: losses.map((row) => row.recon_loss), borderColor: "#f59e0b", tension: 0.25, pointRadius: 1 }
      ]
    },
    options: { scales: { x: { title: { display: true, text: "Epoch" } }, y: { beginAtZero: true } } }
  });
}

document.addEventListener("DOMContentLoaded", () => {
  loadFiles();
  startTrainingPoll();

  $("fileSearch").addEventListener("input", renderFiles);
  $("filesTableBody").addEventListener("click", (event) => {
    const checkbox = event.target.closest(".file-check");
    const row = event.target.closest("tr");
    if (!row) return;
    const filename = row.dataset.file;
    if (checkbox) {
      checkbox.checked ? state.selected.add(filename) : state.selected.delete(filename);
      renderFiles();
      return;
    }
    setActiveFile(filename);
  });
  $("clearSelectionBtn").addEventListener("click", () => {
    state.selected.clear();
    renderFiles();
  });
  $("augmentationBtn").addEventListener("click", () => {
    if (state.activeFile) loadSpectrogram(state.activeFile, true);
  });
  $("runSelectedBtn").addEventListener("click", runSelectedTest);
  $("runBatchBtn").addEventListener("click", runBatch);
  document.querySelectorAll(".sortable-table th").forEach((th) => {
    th.addEventListener("click", () => {
      const key = th.dataset.key;
      state.batchSort.dir = state.batchSort.key === key && state.batchSort.dir === "desc" ? "asc" : "desc";
      state.batchSort.key = key;
      renderBatchTable();
    });
  });
  $("startTrainingBtn").addEventListener("click", startTraining);
  $("stopTrainingBtn").addEventListener("click", stopTraining);
});
