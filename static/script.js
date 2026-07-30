/**
 * Software Behavior Prediction — Frontend logic
 * Multipage: nav and prediction workspace.
 */

(() => {
  "use strict";

  function loadAppConfig() {
    const el = document.getElementById("app-config");
    if (!el) return {};
    try {
      return JSON.parse(el.textContent);
    } catch {
      return {};
    }
  }

  const APP_CONFIG = loadAppConfig();
  const MAX_LENGTH = APP_CONFIG.maxLength ?? 14;

  const activitySelect = document.getElementById("activity-select");
  const btnAdd = document.getElementById("btn-add");
  const btnClearSeq = document.getElementById("btn-clear-seq");
  const btnPredict = document.getElementById("btn-predict");
  const btnReset = document.getElementById("btn-reset");
  const btnClearHistory = document.getElementById("btn-clear-history");
  const sequenceList = document.getElementById("sequence-list");
  const seqCount = document.getElementById("seq-count");
  const resultPlaceholder = document.getElementById("result-placeholder");
  const resultContent = document.getElementById("result-content");
  const predActivity = document.getElementById("pred-activity");
  const predConfidence = document.getElementById("pred-confidence");
  const progressBar = document.getElementById("progress-bar");
  const predMeta = document.getElementById("pred-meta");
  const historyBody = document.getElementById("history-body");
  const navToggle = document.getElementById("nav-toggle");
  const navLinks = document.getElementById("nav-links");
  const toastContainer = document.getElementById("toast-container");
  const isPredictPage = Boolean(btnPredict && activitySelect);

  /** @type {string[]} */
  let sequence = [];
  /** @type {Array<{id:number, sequence:string[], prediction:string, confidence:number, time:string}>} */
  let history = [];
  let historyCounter = 0;

  function showToast(message, type = "success") {
    if (!toastContainer) return;
    const toast = document.createElement("div");
    toast.className = `toast ${type}`;
    toast.textContent = message;
    toastContainer.appendChild(toast);
    setTimeout(() => {
      toast.classList.add("hiding");
      setTimeout(() => toast.remove(), 300);
    }, 3200);
  }

  function escapeHtml(str) {
    return String(str)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  // --------------------------------------------------------------------------
  // Prediction workspace (Predict page only)
  // --------------------------------------------------------------------------
  function renderSequence() {
    if (!seqCount || !sequenceList) return;
    seqCount.textContent = `${sequence.length} / ${MAX_LENGTH}`;

    if (sequence.length === 0) {
      sequenceList.innerHTML =
        '<li class="sequence-empty">No activities added yet. Add at least one to predict.</li>';
    } else {
      sequenceList.innerHTML = sequence
        .map(
          (name, i) => `
          ${i > 0 ? '<li class="seq-arrow" aria-hidden="true">↓ NEXT</li>' : ""}
          <li class="sequence-item">
            <span class="seq-step">${i + 1}</span>
            <span class="seq-name">${escapeHtml(name)}</span>
            <button type="button" class="seq-remove" data-index="${i}" aria-label="Remove activity">×</button>
          </li>`
        )
        .join("");
    }

    if (btnPredict) btnPredict.disabled = sequence.length === 0;
    if (btnClearSeq) btnClearSeq.disabled = sequence.length === 0;
    if (btnAdd) btnAdd.disabled = sequence.length >= MAX_LENGTH;
  }

  function addActivity() {
    const value = activitySelect.value;
    if (!value) {
      showToast("Please select an activity first.", "error");
      return;
    }
    if (sequence.length >= MAX_LENGTH) {
      showToast(`Maximum sequence length is ${MAX_LENGTH}.`, "error");
      return;
    }
    sequence.push(value);
    activitySelect.selectedIndex = 0;
    renderSequence();
    showToast(`Added “${value}” to sequence.`, "success");
  }

  function removeActivity(index) {
    sequence.splice(index, 1);
    renderSequence();
  }

  function clearSequence() {
    sequence = [];
    renderSequence();
  }

  function setLoading(isLoading) {
    if (!btnPredict) return;
    btnPredict.disabled = isLoading || sequence.length === 0;
    if (btnAdd) btnAdd.disabled = isLoading || sequence.length >= MAX_LENGTH;
    const label = btnPredict.querySelector(".btn-label");
    const spinner = btnPredict.querySelector(".btn-spinner");
    if (label) label.hidden = isLoading;
    if (spinner) spinner.hidden = !isLoading;
  }

  async function runPrediction() {
    if (sequence.length === 0) {
      showToast("Add at least one previous activity.", "error");
      return;
    }

    setLoading(true);
    try {
      const response = await fetch("/api/predict", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ activities: sequence }),
      });
      const data = await response.json();
      if (!response.ok || !data.success) {
        throw new Error(data.error || "Prediction request failed.");
      }
      showResult(data);
      addToHistory(sequence.slice(), data.prediction, data.confidence);
      showToast("Prediction completed successfully.", "success");
    } catch (err) {
      showToast(err.message || "Something went wrong.", "error");
    } finally {
      setLoading(false);
    }
  }

  function showResult(data) {
    resultPlaceholder.hidden = true;
    resultContent.hidden = false;
    resultContent.style.animation = "none";
    void resultContent.offsetWidth;
    resultContent.style.animation = "";

    predActivity.textContent = data.prediction;
    predConfidence.textContent = `${data.confidence.toFixed(2)}%`;
    progressBar.style.width = "0%";
    requestAnimationFrame(() => {
      progressBar.style.width = `${Math.min(data.confidence, 100)}%`;
    });

    const seqPreview = data.input_sequence?.join(" → ") || sequence.join(" → ");
    predMeta.textContent = `Based on ${data.sequence_length || sequence.length} prior activit${
      (data.sequence_length || sequence.length) === 1 ? "y" : "ies"
    }: ${seqPreview}`;
  }

  function hideResult() {
    if (!resultPlaceholder) return;
    resultPlaceholder.hidden = false;
    resultContent.hidden = true;
    progressBar.style.width = "0%";
    predActivity.textContent = "";
    predConfidence.textContent = "0%";
    predMeta.textContent = "";
  }

  function addToHistory(seq, prediction, confidence) {
    historyCounter += 1;
    history.unshift({
      id: historyCounter,
      sequence: seq,
      prediction,
      confidence,
      time: new Date().toLocaleTimeString(),
    });
    renderHistory();
  }

  function renderHistory() {
    if (!historyBody) return;
    if (history.length === 0) {
      historyBody.innerHTML =
        '<tr class="history-empty"><td colspan="5">No predictions yet in this session.</td></tr>';
      return;
    }
    historyBody.innerHTML = history
      .map(
        (row) => `
        <tr>
          <td>${row.id}</td>
          <td>
            <div class="seq-chip-row">
              ${row.sequence.map((a) => `<span class="seq-chip">${escapeHtml(a)}</span>`).join("")}
            </div>
          </td>
          <td><strong>${escapeHtml(row.prediction)}</strong></td>
          <td><span class="conf-pill">${row.confidence.toFixed(2)}%</span></td>
          <td>${escapeHtml(row.time)}</td>
        </tr>`
      )
      .join("");
  }

  function clearHistory() {
    history = [];
    historyCounter = 0;
    renderHistory();
    showToast("Session history cleared.", "success");
  }

  function resetAll() {
    clearSequence();
    hideResult();
    if (activitySelect) activitySelect.selectedIndex = 0;
    showToast("Workspace reset.", "success");
  }

  function setupPredictPage() {
    if (!isPredictPage) return;

    btnAdd?.addEventListener("click", addActivity);
    btnClearSeq?.addEventListener("click", () => {
      clearSequence();
      showToast("Sequence cleared.", "success");
    });
    btnPredict?.addEventListener("click", runPrediction);
    btnReset?.addEventListener("click", resetAll);
    btnClearHistory?.addEventListener("click", clearHistory);

    sequenceList?.addEventListener("click", (e) => {
      const btn = e.target.closest(".seq-remove");
      if (!btn) return;
      removeActivity(Number(btn.dataset.index));
    });

    activitySelect?.addEventListener("keydown", (e) => {
      if (e.key === "Enter") {
        e.preventDefault();
        addActivity();
      }
    });

    renderSequence();
    renderHistory();
  }

  // --------------------------------------------------------------------------
  // Nav
  // --------------------------------------------------------------------------
  function setupNav() {
    navToggle?.addEventListener("click", () => {
      const open = navLinks.classList.toggle("open");
      navToggle.setAttribute("aria-expanded", String(open));
    });

    navLinks?.querySelectorAll("a").forEach((link) => {
      link.addEventListener("click", () => {
        navLinks.classList.remove("open");
        navToggle?.setAttribute("aria-expanded", "false");
      });
    });
  }

  function setupReportTable() {
    const table = document.getElementById("classification-report-table");
    if (!table) return;

    const reveal = () => table.classList.add("is-visible");

    if (!("IntersectionObserver" in window)) {
      reveal();
      return;
    }

    const observer = new IntersectionObserver(
      (entries) => {
        entries.forEach((entry) => {
          if (!entry.isIntersecting) return;
          reveal();
          observer.disconnect();
        });
      },
      { threshold: 0.2 }
    );

    observer.observe(table);
  }

  function setup3DCards() {
    const cards = document.querySelectorAll(".card-3d");
    if (!cards.length) return;

    const reduced = window.matchMedia("(prefers-reduced-motion: reduce)").matches;

    if (!("IntersectionObserver" in window) || reduced) {
      cards.forEach((card) => card.classList.add("is-inview"));
      return;
    }

    const observer = new IntersectionObserver(
      (entries) => {
        entries.forEach((entry) => {
          if (entry.isIntersecting) {
            entry.target.classList.add("is-inview");
            observer.unobserve(entry.target);
          }
        });
      },
      { threshold: 0.18 }
    );

    cards.forEach((card) => observer.observe(card));
  }

  function setupTilt3D() {
    if (window.matchMedia("(prefers-reduced-motion: reduce)").matches) return;
    if (window.matchMedia("(hover: none)").matches) return;

    document.querySelectorAll(".tilt-track").forEach((card) => {
      if (card.dataset.tiltBound) return;
      card.dataset.tiltBound = "1";
      const inner = card.querySelector(".card-3d-inner") || card;

      card.addEventListener("pointermove", (e) => {
        const rect = card.getBoundingClientRect();
        const x = (e.clientX - rect.left) / rect.width;
        const y = (e.clientY - rect.top) / rect.height;
        const rotateY = (x - 0.5) * 14;
        const rotateX = (0.5 - y) * 10;
        inner.style.transform = `rotateX(${rotateX}deg) rotateY(${rotateY}deg) translateZ(8px)`;
      });

      card.addEventListener("pointerleave", () => {
        inner.style.transform = "";
      });
    });
  }

  function setupCountUp() {
    const nodes = document.querySelectorAll(".count-up");
    if (!nodes.length) return;

    const animate = (el) => {
      const target = parseFloat(el.dataset.target || "0");
      const suffix = el.dataset.suffix !== undefined ? el.dataset.suffix : "%";
      const isInt = Number.isInteger(target) || !String(el.dataset.target).includes(".");
      const duration = 1100;
      const start = performance.now();

      const tick = (now) => {
        const t = Math.min(1, (now - start) / duration);
        const eased = 1 - Math.pow(1 - t, 3);
        const value = target * eased;
        el.textContent = isInt
          ? `${Math.round(value)}${suffix}`
          : `${value.toFixed(2)}${suffix}`;
        if (t < 1) requestAnimationFrame(tick);
      };

      requestAnimationFrame(tick);
    };

    if (!("IntersectionObserver" in window)) {
      nodes.forEach(animate);
      return;
    }

    const observer = new IntersectionObserver(
      (entries) => {
        entries.forEach((entry) => {
          if (!entry.isIntersecting) return;
          animate(entry.target);
          observer.unobserve(entry.target);
        });
      },
      { threshold: 0.4 }
    );

    nodes.forEach((n) => observer.observe(n));
  }

  function setupSiteFX() {
    const reduced = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    const noHover = window.matchMedia("(hover: none)").matches;

    // Soft cursor glow
    const cursor = document.getElementById("fx-cursor");
    if (cursor && !reduced && !noHover) {
      window.addEventListener(
        "pointermove",
        (e) => {
          cursor.style.left = `${e.clientX}px`;
          cursor.style.top = `${e.clientY}px`;
        },
        { passive: true }
      );
    }

    // Reveal + index all glass cards site-wide
    const cards = document.querySelectorAll(".glass-card:not(.card-3d)");
    cards.forEach((card, i) => {
      card.classList.add("fx-reveal");
      card.style.setProperty("--i", String(i % 8));
    });

    // Auto tilt for main interactive panels
    document
      .querySelectorAll(
        ".predict-card, .result-card, .history-card, .about-card, .info-card, .highlight-card, .cta-band, .chart-card"
      )
      .forEach((el) => {
        if (!el.classList.contains("tilt-track")) el.classList.add("tilt-track");
        if (!el.querySelector(".card-3d-inner")) {
          // wrap children only if not already structured
          if (!el.classList.contains("chart-card") || !el.querySelector(".card-3d-inner")) {
            // For cards without inner wrapper, tilt the card itself
            el.dataset.tiltSelf = "1";
          }
        }
      });

    if (!reduced) {
      const revealTargets = document.querySelectorAll(".fx-reveal, .card-3d");
      if ("IntersectionObserver" in window) {
        const obs = new IntersectionObserver(
          (entries) => {
            entries.forEach((entry) => {
              if (!entry.isIntersecting) return;
              entry.target.classList.add("is-inview");
              obs.unobserve(entry.target);
            });
          },
          { threshold: 0.12 }
        );
        revealTargets.forEach((el) => obs.observe(el));
      } else {
        revealTargets.forEach((el) => el.classList.add("is-inview"));
      }
    } else {
      document.querySelectorAll(".fx-reveal, .card-3d").forEach((el) => el.classList.add("is-inview"));
    }

    // Expand tilt to auto-marked cards
    if (!reduced && !noHover) {
      document.querySelectorAll(".tilt-track").forEach((card) => {
        if (card.dataset.tiltBound) return;
        card.dataset.tiltBound = "1";
        const inner = card.querySelector(".card-3d-inner") || card;

        card.addEventListener("pointermove", (e) => {
          const rect = card.getBoundingClientRect();
          const x = (e.clientX - rect.left) / rect.width;
          const y = (e.clientY - rect.top) / rect.height;
          const rotateY = (x - 0.5) * 12;
          const rotateX = (0.5 - y) * 9;
          inner.style.transform = `rotateX(${rotateX}deg) rotateY(${rotateY}deg) translateZ(6px)`;
        });

        card.addEventListener("pointerleave", () => {
          inner.style.transform = "";
        });
      });
    }

    // Magnetic buttons
    if (!reduced && !noHover) {
      document.querySelectorAll(".btn").forEach((btn) => {
        btn.addEventListener("pointermove", (e) => {
          const rect = btn.getBoundingClientRect();
          const x = e.clientX - rect.left - rect.width / 2;
          const y = e.clientY - rect.top - rect.height / 2;
          btn.style.transform = `translate(${x * 0.12}px, ${y * 0.16}px)`;
        });
        btn.addEventListener("pointerleave", () => {
          btn.style.transform = "";
        });
      });
    }
  }

  setupNav();
  setupPredictPage();
  setupReportTable();
  setup3DCards();
  setupTilt3D();
  setupCountUp();
  setupSiteFX();
})();
