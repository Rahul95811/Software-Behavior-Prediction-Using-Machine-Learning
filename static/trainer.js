/**
 * AI Model Trainer page logic
 */
(() => {
  "use strict";

  const state = {
    uploadPath: null,
    datasetName: null,
    columns: [],
    detected: {},
    jobId: null,
    pollTimer: null,
    comparison: null,
    lstmModelId: null,
  };

  const $ = (id) => document.getElementById(id);

  function toast(msg, type = "success") {
    const box = document.getElementById("toast-container");
    if (!box) return alert(msg);
    const el = document.createElement("div");
    el.className = `toast ${type}`;
    el.textContent = msg;
    box.appendChild(el);
    setTimeout(() => {
      el.classList.add("hiding");
      setTimeout(() => el.remove(), 300);
    }, 3200);
  }

  function showError(msg) {
    const card = $("upload-error");
    if (!card) return;
    card.hidden = false;
    card.textContent = msg;
  }

  function fillSelect(sel, columns, selected, allowEmpty) {
    sel.innerHTML = "";
    if (allowEmpty) {
      const o = document.createElement("option");
      o.value = "";
      o.textContent = "— Not used —";
      sel.appendChild(o);
    }
    columns.forEach((c) => {
      const o = document.createElement("option");
      o.value = c;
      o.textContent = c;
      if (selected && selected === c) o.selected = true;
      sel.appendChild(o);
    });
  }

  function renderOverview(ov) {
    $("overview-card").hidden = false;
    $("columns-card").hidden = false;
    $("settings-card").hidden = false;

    const stats = [
      ["Dataset", ov.name],
      ["Rows", ov.rows],
      ["Columns", ov.columns],
      ["Missing Values", ov.missing_values],
      ["Duplicate Rows", ov.duplicate_rows],
      ["Unique Activities", ov.unique_activities ?? "—"],
      ["Unique Cases", ov.unique_cases ?? "—"],
    ];
    $("overview-stats").innerHTML = stats
      .map(
        ([k, v]) =>
          `<article class="glass-card metric-card"><span class="metric-value" style="font-size:1.25rem">${v}</span><span class="metric-label">${k}</span></article>`
      )
      .join("");

    const cols = ov.column_names || [];
    state.columns = cols;
    state.detected = ov.detected_columns || {};
    fillSelect($("col-case"), cols, state.detected.case_id, false);
    fillSelect($("col-activity"), cols, state.detected.activity, false);
    fillSelect($("col-time"), cols, state.detected.timestamp, true);
    fillSelect($("col-resource"), cols, state.detected.resource, true);
    fillSelect($("col-lifecycle"), cols, state.detected.lifecycle, true);

    const thead = $("preview-table").querySelector("thead");
    const tbody = $("preview-table").querySelector("tbody");
    thead.innerHTML = `<tr>${cols.map((c) => `<th>${c}</th>`).join("")}</tr>`;
    tbody.innerHTML = (ov.preview || [])
      .map(
        (row) =>
          `<tr>${cols.map((c) => `<td>${(row[c] ?? "").toString().slice(0, 40)}</td>`).join("")}</tr>`
      )
      .join("");
  }

  async function uploadFile(file) {
    showError("");
    const fd = new FormData();
    fd.append("file", file);
    toast("Uploading dataset…", "success");
    const res = await fetch("/api/trainer/upload", { method: "POST", body: fd });
    const data = await res.json();
    if (!res.ok || !data.success) throw new Error(data.error || "Upload failed");
    state.uploadPath = data.overview.upload_path;
    state.datasetName = data.overview.name;
    renderOverview(data.overview);
    toast("Dataset loaded successfully.");
  }

  function settingsPayload() {
    return {
      epochs: Number($("set-epochs").value || 8),
      batch_size: Number($("set-batch").value || 64),
      learning_rate: Number($("set-lr").value || 0.001),
      dropout: Number($("set-dropout").value || 0.2),
      embedding_size: Number($("set-embed").value || 64),
      lstm_units: Number($("set-units").value || 64),
      max_length: Number($("set-maxlen").value || 0),
      random_seed: Number($("set-seed").value || 42),
    };
  }

  function columnsPayload() {
    return {
      case_id: $("col-case").value,
      activity: $("col-activity").value,
      timestamp: $("col-time").value || null,
      resource: $("col-resource").value || null,
      lifecycle: $("col-lifecycle").value || null,
    };
  }

  function appendLog(msg) {
    const box = $("train-logs");
    const line = document.createElement("div");
    line.textContent = msg;
    box.appendChild(line);
    box.scrollTop = box.scrollHeight;
  }

  function renderLstmResult(result) {
    $("result-card-train").hidden = false;
    const m = result.metrics || {};
    state.lstmModelId = result.model_id;
    $("lstm-result-stats").innerHTML = [
      ["Accuracy", `${m.accuracy}%`],
      ["Precision", `${m.precision}%`],
      ["Recall", `${m.recall}%`],
      ["F1 Score", `${m.f1}%`],
      ["Train Time", m.train_time_label],
      ["Params", m.params],
    ]
      .map(
        ([k, v]) =>
          `<article class="glass-card metric-card"><span class="metric-value" style="font-size:1.3rem">${v}</span><span class="metric-label">${k}</span></article>`
      )
      .join("");

    $("lstm-report").textContent = result.classification_report || "";
    const plots = result.plots || {};
    const modelId = result.model_id;
    const predictLink = $("link-predict-model");
    if (predictLink) {
      predictLink.hidden = false;
      predictLink.href = `/predict-model/${encodeURIComponent(modelId)}`;
    }
    $("lstm-plots").innerHTML = Object.keys(plots)
      .map((k) => {
        const kind = k;
        return `<figure><img src="/api/models/${modelId}/plot/${kind}" alt="${k}" /><figcaption>${k.replaceAll("_", " ")}</figcaption></figure>`;
      })
      .join("");
    $("btn-compare").hidden = false;
  }

  function highlightCompareTable(results) {
    const tbody = $("compare-table").querySelector("tbody");
    const keys = ["accuracy", "precision", "recall", "f1"];
    const best = {};
    keys.forEach((k) => {
      best[k] = Math.max(...results.map((r) => Number(r[k] || 0)));
    });
    best.val_loss = Math.min(...results.map((r) => Number(r.val_loss || 9e9)));

    tbody.innerHTML = results
      .map((r) => {
        const cell = (key, val, lowerBetter = false) => {
          const num = Number(r[key]);
          const win = lowerBetter ? num === best[key] : num === best[key];
          return `<td class="${win ? "best-cell" : ""}">${val}</td>`;
        };
        return `<tr>
          <td><strong>${r.model_type}</strong></td>
          ${cell("accuracy", r.accuracy + "%")}
          ${cell("precision", r.precision + "%")}
          ${cell("recall", r.recall + "%")}
          ${cell("f1", r.f1 + "%")}
          ${cell("val_loss", r.val_loss, true)}
          <td>${r.train_time_label}</td>
          <td>${r.params}</td>
        </tr>`;
      })
      .join("");
  }

  async function pollJob() {
    if (!state.jobId) return;
    const res = await fetch(`/api/trainer/status/${state.jobId}`);
    const data = await res.json();
    if (!data.success) return;
    const job = data.job;
    $("progress-card").hidden = false;
    $("progress-message").textContent = job.message || job.stage;
    $("train-progress-bar").style.width = `${job.progress || 0}%`;
    if (job.epoch) $("lm-epoch").textContent = `${job.epoch}/${job.epochs || "?"}`;
    if (job.accuracy != null) $("lm-acc").textContent = `${job.accuracy}%`;
    if (job.loss != null) $("lm-loss").textContent = job.loss;
    if (job.val_accuracy != null) $("lm-vacc").textContent = `${job.val_accuracy}%`;
    if (job.eta) $("lm-eta").textContent = job.eta;

    const logs = job.logs || [];
    const box = $("train-logs");
    if (box.childElementCount < logs.length) {
      logs.slice(box.childElementCount).forEach((l) => appendLog(`[${l.t}] ${l.msg}`));
    }

    if (job.status === "completed" && job.result) {
      clearInterval(state.pollTimer);
      state.pollTimer = null;
      $("btn-train-lstm").disabled = false;
      renderLstmResult(job.result);
      toast("LSTM training completed.");
    } else if (job.status === "compared" && job.comparison) {
      clearInterval(state.pollTimer);
      state.pollTimer = null;
      $("btn-compare").disabled = false;
      state.comparison = job.comparison;
      $("compare-card").hidden = false;
      highlightCompareTable(job.comparison.results || []);
      const rec = job.comparison.recommendation || {};
      $("recommend-model").textContent = rec.model_type || "—";
      $("recommend-reasons").innerHTML = (rec.reason || [])
        .map((r) => `<li>${r}</li>`)
        .join("");
      toast("Comparison finished.");
    } else if (job.status === "error") {
      clearInterval(state.pollTimer);
      state.pollTimer = null;
      $("btn-train-lstm").disabled = false;
      $("btn-compare").disabled = false;
      toast(job.error || job.message || "Training failed", "error");
    }
  }

  async function startTrain() {
    if (!state.uploadPath) return toast("Upload a dataset first.", "error");
    const cols = columnsPayload();
    if (!cols.case_id || !cols.activity) return toast("Case ID and Activity are required.", "error");

    $("btn-train-lstm").disabled = true;
    $("progress-card").hidden = false;
    $("train-logs").innerHTML = "";
    $("result-card-train").hidden = true;
    $("compare-card").hidden = true;
    $("btn-compare").hidden = true;

    const res = await fetch("/api/trainer/train", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        upload_path: state.uploadPath,
        dataset_name: state.datasetName,
        columns: cols,
        settings: settingsPayload(),
      }),
    });
    const data = await res.json();
    if (!res.ok || !data.success) {
      $("btn-train-lstm").disabled = false;
      throw new Error(data.error || "Failed to start training");
    }
    state.jobId = data.job_id;
    toast("LSTM training started…");
    state.pollTimer = setInterval(pollJob, 1200);
    pollJob();
  }

  async function startCompare() {
    if (!state.jobId) return toast("Train LSTM first.", "error");
    $("btn-compare").disabled = true;
    $("compare-card").hidden = true;
    const res = await fetch("/api/trainer/compare", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ job_id: state.jobId }),
    });
    const data = await res.json();
    if (!res.ok || !data.success) {
      $("btn-compare").disabled = false;
      throw new Error(data.error || "Comparison failed to start");
    }
    toast("Comparing Simple RNN, GRU, and Bi-LSTM…");
    state.pollTimer = setInterval(pollJob, 1200);
    pollJob();
  }

  async function activateByType(modelType) {
    // legacy no-op kept out — navigation handled by Predict links
  }

  // Wire UI
  const zone = $("upload-zone");
  const fileInput = $("dataset-file");
  $("btn-browse")?.addEventListener("click", () => fileInput.click());
  zone?.addEventListener("click", (e) => {
    if (e.target.id !== "btn-browse") fileInput.click();
  });
  zone?.addEventListener("dragover", (e) => {
    e.preventDefault();
    zone.classList.add("drag");
  });
  zone?.addEventListener("dragleave", () => zone.classList.remove("drag"));
  zone?.addEventListener("drop", async (e) => {
    e.preventDefault();
    zone.classList.remove("drag");
    const file = e.dataTransfer.files?.[0];
    if (file) {
      try {
        await uploadFile(file);
      } catch (err) {
        showError(err.message);
        toast(err.message, "error");
      }
    }
  });
  fileInput?.addEventListener("change", async () => {
    const file = fileInput.files?.[0];
    if (!file) return;
    try {
      await uploadFile(file);
    } catch (err) {
      showError(err.message);
      toast(err.message, "error");
    }
  });

  $("btn-train-lstm")?.addEventListener("click", async () => {
    try {
      await startTrain();
    } catch (err) {
      toast(err.message, "error");
    }
  });
  $("btn-compare")?.addEventListener("click", async () => {
    try {
      await startCompare();
    } catch (err) {
      toast(err.message, "error");
    }
  });

  function modelPredictUrl(modelId) {
    return `/predict-model/${encodeURIComponent(modelId)}`;
  }

  $("btn-keep-lstm")?.addEventListener("click", (e) => {
    e.preventDefault();
    if (!state.lstmModelId) return toast("Train LSTM first.", "error");
    window.location.href = modelPredictUrl(state.lstmModelId);
  });

  $("btn-use-recommended")?.addEventListener("click", (e) => {
    e.preventDefault();
    const results = state.comparison?.results || [];
    const recType = state.comparison?.recommendation?.model_type;
    const match = results.find((r) => r.model_type === recType) || results[0];
    if (!match?.model_id) return toast("Recommended model not found.", "error");
    window.location.href = modelPredictUrl(match.model_id);
  });
})();
