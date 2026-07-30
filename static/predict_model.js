/**
 * Dedicated per-model prediction page
 */
(() => {
  "use strict";

  const cfgEl = document.getElementById("pm-config");
  if (!cfgEl) return;

  let cfg = {};
  try {
    cfg = JSON.parse(cfgEl.textContent);
  } catch {
    return;
  }

  const MODEL_ID = cfg.modelId;
  const MAX_LENGTH = cfg.maxLength || 14;
  const ALL = cfg.activities || [];

  /** @type {string[]} */
  let sequence = [];

  const picker = document.getElementById("activity-picker");
  const search = document.getElementById("activity-search");
  const list = document.getElementById("sequence-list");
  const count = document.getElementById("seq-count");
  const btnPredict = document.getElementById("btn-predict-next");
  const btnClear = document.getElementById("btn-clear-sel");
  const btnClear2 = document.getElementById("btn-clear-sel-2");
  const btnAgain = document.getElementById("btn-predict-again");
  const toastBox = document.getElementById("toast-container");

  function toast(msg, type = "success") {
    if (!toastBox) return;
    const el = document.createElement("div");
    el.className = `toast ${type}`;
    el.textContent = msg;
    toastBox.appendChild(el);
    setTimeout(() => {
      el.classList.add("hiding");
      setTimeout(() => el.remove(), 300);
    }, 3000);
  }

  function escapeHtml(s) {
    return String(s)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function renderSequence() {
    count.textContent = `${sequence.length} / ${MAX_LENGTH}`;
    btnPredict.disabled = sequence.length === 0;

    if (!sequence.length) {
      list.innerHTML = '<li class="sequence-empty">No activities selected yet.</li>';
      return;
    }

    list.innerHTML = sequence
      .map(
        (name, i) => `
        ${i > 0 ? '<li class="seq-arrow" aria-hidden="true">↓ NEXT</li>' : ""}
        <li class="sequence-item" draggable="true" data-index="${i}">
          <span class="seq-step">${i + 1}</span>
          <span class="seq-name">${escapeHtml(name)}</span>
          <div class="seq-controls">
            <button type="button" class="seq-move" data-dir="up" data-index="${i}" ${i === 0 ? "disabled" : ""} title="Move up">↑</button>
            <button type="button" class="seq-move" data-dir="down" data-index="${i}" ${i === sequence.length - 1 ? "disabled" : ""} title="Move down">↓</button>
            <button type="button" class="seq-remove" data-index="${i}" aria-label="Remove">×</button>
          </div>
        </li>`
      )
      .join("");
  }

  function addActivity(name) {
    if (!name) return;
    if (sequence.length >= MAX_LENGTH) {
      toast(`Maximum sequence length is ${MAX_LENGTH}.`, "error");
      return;
    }
    sequence.push(name);
    renderSequence();
  }

  function clearSelection() {
    sequence = [];
    renderSequence();
    document.getElementById("pm-placeholder").hidden = false;
    document.getElementById("pm-result").hidden = true;
    document.getElementById("pm-viz").hidden = true;
  }

  function filterPicker(q) {
    const query = (q || "").toLowerCase().trim();
    picker.querySelectorAll(".activity-chip").forEach((btn) => {
      const text = btn.dataset.activity.toLowerCase();
      btn.hidden = Boolean(query) && !text.includes(query);
    });
  }

  function setLoading(on) {
    btnPredict.disabled = on || sequence.length === 0;
    const label = btnPredict.querySelector(".btn-label");
    const spinner = btnPredict.querySelector(".btn-spinner");
    if (label) label.hidden = on;
    if (spinner) spinner.hidden = !on;
  }

  function renderBars(container, items, highlight) {
    const max = Math.max(...items.map((i) => i.probability), 1);
    container.innerHTML = items
      .map((item) => {
        const pct = item.probability;
        const width = Math.max(2, (pct / max) * 100);
        const hi = item.activity === highlight ? " highlight" : "";
        return `<div class="prob-row${hi}">
          <div class="prob-label">${escapeHtml(item.activity)}</div>
          <div class="prob-track"><span style="width:${width}%"></span></div>
          <div class="prob-val">${pct.toFixed(2)}%</div>
        </div>`;
      })
      .join("");
  }

  function showResult(data) {
    document.getElementById("pm-placeholder").hidden = true;
    document.getElementById("pm-result").hidden = false;
    document.getElementById("pm-viz").hidden = false;

    document.getElementById("pm-prediction").textContent = data.prediction;
    document.getElementById("pm-confidence").textContent = `${data.confidence.toFixed(2)}%`;
    document.getElementById("pm-time").textContent = `${data.prediction_time_ms} ms`;

    const bar = document.getElementById("pm-bar");
    bar.style.width = "0%";
    requestAnimationFrame(() => {
      bar.style.width = `${Math.min(data.confidence, 100)}%`;
    });

    document.getElementById("pm-top5").innerHTML = (data.top5 || [])
      .map(
        (t, i) =>
          `<div class="top5-item${i === 0 ? " winner" : ""}">
            <span class="rank">#${i + 1}</span>
            <span class="name">${escapeHtml(t.activity)}</span>
            <span class="pct">${t.probability.toFixed(2)}%</span>
          </div>`
      )
      .join("");

    renderBars(document.getElementById("pm-top-bars"), data.top5 || [], data.prediction);
    renderBars(
      document.getElementById("pm-dist-bars"),
      (data.distribution || []).slice(0, 14),
      data.prediction
    );
  }

  async function runPredict() {
    if (!sequence.length) return toast("Select at least one previous activity.", "error");
    setLoading(true);
    try {
      const res = await fetch(`/api/models/${encodeURIComponent(MODEL_ID)}/predict`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ activities: sequence }),
      });
      const data = await res.json();
      if (!res.ok || !data.success) throw new Error(data.error || "Prediction failed");
      showResult(data);
      toast("Prediction completed.");
    } catch (err) {
      toast(err.message, "error");
    } finally {
      setLoading(false);
    }
  }

  // Events
  picker?.addEventListener("click", (e) => {
    const btn = e.target.closest(".activity-chip");
    if (!btn) return;
    addActivity(btn.dataset.activity);
  });

  search?.addEventListener("input", () => filterPicker(search.value));

  list?.addEventListener("click", (e) => {
    const rem = e.target.closest(".seq-remove");
    if (rem) {
      sequence.splice(Number(rem.dataset.index), 1);
      renderSequence();
      return;
    }
    const move = e.target.closest(".seq-move");
    if (move) {
      const i = Number(move.dataset.index);
      const j = move.dataset.dir === "up" ? i - 1 : i + 1;
      if (j < 0 || j >= sequence.length) return;
      const tmp = sequence[i];
      sequence[i] = sequence[j];
      sequence[j] = tmp;
      renderSequence();
    }
  });

  // Drag reorder
  let dragFrom = null;
  list?.addEventListener("dragstart", (e) => {
    const item = e.target.closest(".sequence-item");
    if (!item) return;
    dragFrom = Number(item.dataset.index);
    e.dataTransfer.effectAllowed = "move";
  });
  list?.addEventListener("dragover", (e) => {
    e.preventDefault();
  });
  list?.addEventListener("drop", (e) => {
    e.preventDefault();
    const item = e.target.closest(".sequence-item");
    if (!item || dragFrom == null) return;
    const to = Number(item.dataset.index);
    const [moved] = sequence.splice(dragFrom, 1);
    sequence.splice(to, 0, moved);
    dragFrom = null;
    renderSequence();
  });

  btnPredict?.addEventListener("click", runPredict);
  btnAgain?.addEventListener("click", runPredict);
  btnClear?.addEventListener("click", clearSelection);
  btnClear2?.addEventListener("click", clearSelection);

  renderSequence();
})();
