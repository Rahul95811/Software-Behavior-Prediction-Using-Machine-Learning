/**
 * Model Manager page logic
 */
(() => {
  "use strict";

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

  const kinds = [
    ["model", "Model (.keras)"],
    ["encoder", "Encoder"],
    ["max_length", "Max Length"],
    ["metrics", "Metrics JSON"],
    ["history", "Training History"],
    ["classification_report", "Classification Report"],
    ["accuracy_graph", "Accuracy Graph"],
    ["loss_graph", "Loss Graph"],
    ["confusion_matrix", "Confusion Matrix"],
    ["zip", "ZIP Package"],
  ];

  function renderArtifactLinks() {
    const id = document.getElementById("artifact-model")?.value;
    const box = document.getElementById("artifact-links");
    if (!id || !box) return;
    box.innerHTML = kinds
      .map(
        ([k, label]) =>
          `<a class="btn btn-ghost btn-sm" href="/api/models/${encodeURIComponent(id)}/download/${k}">${label}</a>`
      )
      .join("");
  }

  document.getElementById("artifact-model")?.addEventListener("change", renderArtifactLinks);
  renderArtifactLinks();

  document.querySelectorAll(".btn-rename").forEach((btn) => {
    btn.addEventListener("click", async () => {
      const name = prompt("New model name:", btn.dataset.name || "");
      if (!name) return;
      const res = await fetch("/api/models/rename", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ model_id: btn.dataset.id, name }),
      });
      const data = await res.json();
      if (!res.ok || !data.success) return toast(data.error || "Rename failed", "error");
      toast("Renamed.");
      location.reload();
    });
  });

  document.querySelectorAll(".btn-delete").forEach((btn) => {
    btn.addEventListener("click", async () => {
      if (!confirm("Delete this trained model permanently?")) return;
      const res = await fetch("/api/models/delete", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ model_id: btn.dataset.id }),
      });
      const data = await res.json();
      if (!res.ok || !data.success) return toast(data.error || "Delete failed", "error");
      toast("Deleted.");
      location.reload();
    });
  });
})();
