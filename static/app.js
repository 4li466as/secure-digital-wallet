// ---- Mobile navigation toggle ------------------------------------------------
(function () {
  const toggle = document.querySelector(".nav-toggle");
  const nav = document.getElementById("primary-nav");
  if (!toggle || !nav) return;
  function setOpen(open) {
    nav.classList.toggle("open", open);
    toggle.setAttribute("aria-expanded", open ? "true" : "false");
    toggle.setAttribute("aria-label", open ? "Close navigation menu" : "Open navigation menu");
  }
  toggle.addEventListener("click", () => setOpen(!nav.classList.contains("open")));
  nav.querySelectorAll("a").forEach((a) => a.addEventListener("click", () => setOpen(false)));
  window.addEventListener("resize", () => { if (window.innerWidth > 760) setOpen(false); });
})();

// ---- Custom Scan scope panel ------------------------------------------------
(function () {
  const panel = document.getElementById("scope-panel");
  const form = document.getElementById("scan-form");
  if (!panel || !form) return;
  const radios = form.querySelectorAll('input[name="mode"]');
  function sync() {
    const custom = form.querySelector('input[name="mode"]:checked').value === "custom";
    panel.style.display = custom ? "" : "none";
    panel.querySelectorAll('input[type="checkbox"]')
      .forEach((box) => { if (!box.closest(".source").classList.contains("disabled")) box.disabled = !custom; });
  }
  radios.forEach((r) => r.addEventListener("change", sync));
  sync();
})();

// ---- Scan progress polling --------------------------------------------------
(function () {
  const card = document.getElementById("progress-card");
  if (!card) return;
  const scanId = card.dataset.scan;
  const bar = document.getElementById("bar");
  const stage = document.getElementById("stage");
  const message = document.getElementById("message");
  const error = document.getElementById("error");
  const steps = Array.from(document.querySelectorAll("#steps li"));
  let order = steps.map((li) => li.dataset.stage);
  let done = false;

  function paint(job) {
    if (!job) return;
    bar.style.width = (job.progress || 3) + "%";
    stage.textContent = (job.stage || "working").replace(/_/g, " ");
    message.textContent = job.message || "";
    const current = order.indexOf(job.stage);
    steps.forEach((li, i) => {
      li.classList.toggle("done", current > i || job.state === "done");
      li.classList.toggle("active", current === i && job.state !== "done");
    });
    if (job.state === "error") {
      error.hidden = false;
      error.textContent = job.error || "Scan failed.";
      done = true;
    }
    if (job.state === "done") {
      done = true;
      message.textContent = "Scan complete — loading results…";
      setTimeout(() => window.location.reload(), 700);
    }
  }

  async function poll() {
    if (done) return;
    try {
      const res = await fetch(`/api/scan/${scanId}/status`, { headers: { Accept: "application/json" } });
      if (res.ok) {
        const data = await res.json();
        paint(data.job);
        if (!data.job && data.scan && data.scan.status !== "running") {
          window.location.reload();
          return;
        }
      }
    } catch (err) {
      /* transient network error: keep polling */
    }
    setTimeout(poll, 900);
  }
  poll();
})();
