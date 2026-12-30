(function () {
  "use strict";

  const MAX_FILE_SIZE_BYTES = 5 * 1024 * 1024; // 5 MB
  const ALLOWED_TYPES = ["image/jpeg", "image/png"];
  const ALLOWED_EXTS = [".jpg", ".jpeg", ".png"];

  const state = {
    personPhotoDataUrl: null,
    identifyPhotoDataUrl: null,
    reconstructedDataUrl: null,
    currentTool: "brush",
    brushSize: 24,
    isDrawing: false,
    maskHistory: [],
    hasMask: false,
    currentSection: "database",
    matchThreshold: 30,
  };

  /* -------------------- DOM HELPERS -------------------- */
  const $ = (id) => document.getElementById(id);

  function showToast(message, type = "info") {
    const container = $("toastContainer");
    const toast = document.createElement("div");
    toast.className = `toast${type === "error" ? " error" : ""}`;
    toast.textContent = message;
    container.appendChild(toast);
    setTimeout(() => {
      toast.style.opacity = "0";
      toast.style.transition = "opacity 0.25s ease";
      setTimeout(() => toast.remove(), 260);
    }, 3200);
  }

  function formatBytes(bytes) {
    if (bytes < 1024) return `${bytes} B`;
    if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
    return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
  }

  function escapeHtml(value) {
    return String(value ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#039;");
  }

  function validateImageFile(file) {
    if (!file) {
      return "Please select an image file.";
    }
    const lowerName = (file.name || "").toLowerCase();
    const hasValidExt = ALLOWED_EXTS.some((ext) => lowerName.endsWith(ext));
    const hasValidType = ALLOWED_TYPES.includes(file.type);

    if (!hasValidType && !hasValidExt) {
      return "Invalid file format. Only JPG and PNG images are accepted.";
    }
    if (file.size > MAX_FILE_SIZE_BYTES) {
      return `File is too large (${formatBytes(file.size)}). Maximum allowed size is 5 MB.`;
    }
    return null;
  }

  function readFileAsDataUrl(file) {
    return new Promise((resolve, reject) => {
      const reader = new FileReader();
      reader.onload = () => resolve(String(reader.result));
      reader.onerror = () => reject(new Error("Could not read image file."));
      reader.readAsDataURL(file);
    });
  }

  /* -------------------- NAVIGATION -------------------- */
  function initNavigation() {
    const navItems = document.querySelectorAll(".nav-item");
    const sections = document.querySelectorAll(".page-section");
    const sidebar = $("sidebar");
    const backdrop = $("sidebarBackdrop");
    const menuToggle = $("menuToggle");

    function closeMobileMenu() {
      sidebar.classList.remove("open");
      backdrop.classList.remove("open");
      menuToggle.setAttribute("aria-expanded", "false");
    }

    function switchSection(sectionName) {
      state.currentSection = sectionName;

      navItems.forEach((btn) => {
        const active = btn.dataset.section === sectionName;
        btn.classList.toggle("active", active);
        if (active) {
          btn.setAttribute("aria-current", "page");
        } else {
          btn.removeAttribute("aria-current");
        }
      });

      sections.forEach((sec) => {
        sec.classList.toggle("active", sec.id === `section-${sectionName}`);
      });

      if (sectionName === "history") {
        loadHistory();
      } else if (sectionName === "database") {
        loadPeople($("peopleSearch").value);
      }

      closeMobileMenu();
    }

    navItems.forEach((btn) => {
      btn.addEventListener("click", () => switchSection(btn.dataset.section));
    });

    menuToggle.addEventListener("click", () => {
      const isOpen = sidebar.classList.toggle("open");
      backdrop.classList.toggle("open", isOpen);
      menuToggle.setAttribute("aria-expanded", String(isOpen));
    });

    backdrop.addEventListener("click", closeMobileMenu);
  }

  /* -------------------- DROPZONE HELPER -------------------- */
  function setupDropzone({
    zoneEl,
    inputEl,
    emptyEl,
    previewEl,
    previewImgEl,
    metaEl,
    clearBtnEl,
    errorEl,
    onSelect,
    onClear,
  }) {
    async function handleFile(file) {
      const error = validateImageFile(file);
      if (error) {
        errorEl.textContent = error;
        showToast(error, "error");
        return;
      }

      try {
        const dataUrl = await readFileAsDataUrl(file);
        errorEl.textContent = "";
        previewImgEl.src = dataUrl;
        metaEl.textContent = `${file.name} · ${formatBytes(file.size)}`;
        emptyEl.classList.add("hidden");
        previewEl.classList.remove("hidden");
        onSelect(dataUrl, file);
      } catch (err) {
        errorEl.textContent = err.message || "Failed to load image.";
      }
    }

    zoneEl.addEventListener("click", (e) => {
      if (e.target === clearBtnEl || clearBtnEl.contains(e.target)) return;
      inputEl.click();
    });

    zoneEl.addEventListener("keydown", (e) => {
      if (e.key === "Enter" || e.key === " ") {
        e.preventDefault();
        inputEl.click();
      }
    });

    inputEl.addEventListener("change", () => {
      const file = inputEl.files && inputEl.files[0];
      if (file) handleFile(file);
    });

    ["dragenter", "dragover"].forEach((evt) => {
      zoneEl.addEventListener(evt, (e) => {
        e.preventDefault();
        zoneEl.classList.add("dragover");
      });
    });

    ["dragleave", "drop"].forEach((evt) => {
      zoneEl.addEventListener(evt, (e) => {
        e.preventDefault();
        zoneEl.classList.remove("dragover");
      });
    });

    zoneEl.addEventListener("drop", (e) => {
      const file = e.dataTransfer && e.dataTransfer.files && e.dataTransfer.files[0];
      if (file) handleFile(file);
    });

    clearBtnEl.addEventListener("click", (e) => {
      e.stopPropagation();
      inputEl.value = "";
      previewImgEl.removeAttribute("src");
      metaEl.textContent = "";
      errorEl.textContent = "";
      previewEl.classList.add("hidden");
      emptyEl.classList.remove("hidden");
      onClear();
    });
  }

  /* -------------------- SECTION 1: DATABASE -------------------- */
  async function loadPeople(query = "") {
    const grid = $("peopleGrid");
    const emptyState = $("peopleEmptyState");
    const people = await window.getPeople(query);

    if (!query.trim()) {
      $("dbCount").textContent = String(people.length);
    }

    grid.innerHTML = "";
    if (people.length === 0) {
      emptyState.classList.remove("hidden");
      return;
    }
    emptyState.classList.add("hidden");

    people.forEach((person) => {
      const card = document.createElement("article");
      card.className = "person-card";
      card.innerHTML = `
        <div class="person-avatar-wrap">
          <img src="${escapeHtml(person.photo)}" alt="${escapeHtml(person.name)} placeholder photo" />
        </div>
        <div class="person-body">
          <h4 class="person-name">${escapeHtml(person.name)}</h4>
          <span class="person-id">${escapeHtml(person.id)}</span>
          <div class="person-meta">
            <span>${escapeHtml(person.age)} yrs · ${escapeHtml(person.gender)}</span>
            <button type="button" class="btn-danger-ghost" data-delete-id="${escapeHtml(person.id)}" aria-label="Delete ${escapeHtml(person.name)}">Delete</button>
          </div>
        </div>
      `;
      grid.appendChild(card);
    });

    grid.querySelectorAll("[data-delete-id]").forEach((btn) => {
      btn.addEventListener("click", async () => {
        const id = btn.dataset.deleteId;
        btn.disabled = true;
        try {
          await window.deletePerson(id);
          showToast(`Deleted profile ${id}.`);
          loadPeople($("peopleSearch").value);
        } catch (err) {
          showToast(err.message || "Could not delete profile.", "error");
          btn.disabled = false;
        }
      });
    });
  }

  function initDatabaseSection() {
    setupDropzone({
      zoneEl: $("personDropzone"),
      inputEl: $("personPhotoInput"),
      emptyEl: $("personDropzoneEmpty"),
      previewEl: $("personDropzonePreview"),
      previewImgEl: $("personPreviewImg"),
      metaEl: $("personPreviewMeta"),
      clearBtnEl: $("clearPersonPhoto"),
      errorEl: $("personPhotoError"),
      onSelect: (dataUrl) => {
        state.personPhotoDataUrl = dataUrl;
      },
      onClear: () => {
        state.personPhotoDataUrl = null;
      },
    });

    $("addPersonForm").addEventListener("submit", async (e) => {
      e.preventDefault();
      const formError = $("personFormError");
      formError.textContent = "";

      const name = $("personName").value.trim();
      const id = $("personId").value.trim();
      const age = $("personAge").value.trim();
      const gender = $("personGender").value;

      if (!name || !id || !age || !gender) {
        formError.textContent = "Please fill in name, person ID, age, and gender.";
        return;
      }

      const submitBtn = $("addPersonSubmit");
      submitBtn.disabled = true;
      submitBtn.textContent = "Saving...";

      try {
        await window.addPerson({
          name,
          id,
          age: Number(age),
          gender,
          photo: state.personPhotoDataUrl,
        });

        $("addPersonForm").reset();
        $("clearPersonPhoto").click();
        showToast(`Saved ${name} (${id}) to database.`);
        loadPeople($("peopleSearch").value);
      } catch (err) {
        formError.textContent = err.message || "Failed to save profile.";
        showToast(formError.textContent, "error");
      } finally {
        submitBtn.disabled = false;
        submitBtn.textContent = "Save to Database";
      }
    });

    let searchTimer = null;
    $("peopleSearch").addEventListener("input", (e) => {
      clearTimeout(searchTimer);
      const q = e.target.value;
      searchTimer = setTimeout(() => loadPeople(q), 180);
    });

    loadPeople();
  }

  /* -------------------- SECTION 2: IDENTIFY -------------------- */
  function updateStepper(activeStep) {
    document.querySelectorAll("#identifyStepper .step").forEach((el) => {
      const stepNum = Number(el.dataset.step);
      el.classList.toggle("active", stepNum === activeStep);
      el.classList.toggle("done", stepNum < activeStep);
    });
  }

  function setCanvasToolsEnabled(enabled) {
    $("toolBrush").disabled = !enabled;
    $("toolEraser").disabled = !enabled;
    $("brushSize").disabled = !enabled;
    $("undoMaskBtn").disabled = !enabled || state.maskHistory.length === 0;
    $("clearMaskBtn").disabled = !enabled;
    $("reconstructBtn").disabled = !enabled;
    $("maskStatusText").textContent = enabled
      ? "Paint over damaged regions to include them in the mask"
      : "Upload a photo to enable masking";
  }

  function loadImageIntoCanvases(dataUrl) {
    const photoCanvas = $("photoCanvas");
    const maskCanvas = $("maskCanvas");
    const img = new Image();

    img.onload = () => {
      const maxWidth = 720;
      const maxHeight = 460;
      let w = img.naturalWidth;
      let h = img.naturalHeight;

      const scale = Math.min(maxWidth / w, maxHeight / h, 1);
      w = Math.round(w * scale);
      h = Math.round(h * scale);

      photoCanvas.width = w;
      photoCanvas.height = h;
      maskCanvas.width = w;
      maskCanvas.height = h;

      const pCtx = photoCanvas.getContext("2d");
      pCtx.clearRect(0, 0, w, h);
      pCtx.drawImage(img, 0, 0, w, h);

      const mCtx = maskCanvas.getContext("2d");
      mCtx.clearRect(0, 0, w, h);

      state.maskHistory = [];
      state.hasMask = false;

      $("canvasPlaceholder").classList.add("hidden");
      $("canvasStack").classList.remove("hidden");
      setCanvasToolsEnabled(true);
      updateStepper(2);
    };

    img.src = dataUrl;
  }

  function clearIdentifyWorkflow() {
    state.identifyPhotoDataUrl = null;
    state.reconstructedDataUrl = null;
    state.maskHistory = [];
    state.hasMask = false;

    $("canvasStack").classList.add("hidden");
    $("canvasPlaceholder").classList.remove("hidden");
    $("stepCard4").classList.add("hidden");
    $("stepCard5").classList.add("hidden");
    $("candidatesGrid").innerHTML = "";
    $("noMatchBanner").classList.add("hidden");
    setCanvasToolsEnabled(false);
    updateStepper(1);
  }

  function getCanvasCoords(canvas, event) {
    const rect = canvas.getBoundingClientRect();
    const scaleX = canvas.width / rect.width;
    const scaleY = canvas.height / rect.height;
    return {
      x: (event.clientX - rect.left) * scaleX,
      y: (event.clientY - rect.top) * scaleY,
    };
  }

  function pushMaskSnapshot() {
    const maskCanvas = $("maskCanvas");
    const ctx = maskCanvas.getContext("2d");
    const snapshot = ctx.getImageData(0, 0, maskCanvas.width, maskCanvas.height);
    state.maskHistory.push(snapshot);
    if (state.maskHistory.length > 20) {
      state.maskHistory.shift();
    }
    $("undoMaskBtn").disabled = false;
  }

  function drawStroke(x, y) {
    const maskCanvas = $("maskCanvas");
    const ctx = maskCanvas.getContext("2d");
    ctx.save();
    ctx.lineCap = "round";
    ctx.lineJoin = "round";

    if (state.currentTool === "eraser") {
      ctx.globalCompositeOperation = "destination-out";
      ctx.fillStyle = "rgba(0,0,0,1)";
    } else {
      ctx.globalCompositeOperation = "source-over";
      ctx.fillStyle = "rgba(20, 184, 166, 0.55)";
    }

    ctx.beginPath();
    ctx.arc(x, y, state.brushSize / 2, 0, Math.PI * 2);
    ctx.fill();
    ctx.restore();
    state.hasMask = true;
  }

  function initCanvasTools() {
    const maskCanvas = $("maskCanvas");
    const toolBrush = $("toolBrush");
    const toolEraser = $("toolEraser");
    const brushSizeInput = $("brushSize");
    const brushSizeValue = $("brushSizeValue");

    toolBrush.addEventListener("click", () => {
      state.currentTool = "brush";
      toolBrush.classList.add("active");
      toolEraser.classList.remove("active");
    });

    toolEraser.addEventListener("click", () => {
      state.currentTool = "eraser";
      toolEraser.classList.add("active");
      toolBrush.classList.remove("active");
    });

    brushSizeInput.addEventListener("input", () => {
      state.brushSize = Number(brushSizeInput.value);
      brushSizeValue.textContent = `${state.brushSize} px`;
    });

    maskCanvas.addEventListener("pointerdown", (e) => {
      if (!state.identifyPhotoDataUrl) return;
      e.preventDefault();
      maskCanvas.setPointerCapture(e.pointerId);
      pushMaskSnapshot();
      state.isDrawing = true;
      const { x, y } = getCanvasCoords(maskCanvas, e);
      drawStroke(x, y);
    });

    maskCanvas.addEventListener("pointermove", (e) => {
      if (!state.isDrawing) return;
      const { x, y } = getCanvasCoords(maskCanvas, e);
      drawStroke(x, y);
    });

    const stopDrawing = () => {
      state.isDrawing = false;
    };

    maskCanvas.addEventListener("pointerup", stopDrawing);
    maskCanvas.addEventListener("pointercancel", stopDrawing);
    maskCanvas.addEventListener("pointerleave", stopDrawing);

    $("undoMaskBtn").addEventListener("click", () => {
      if (state.maskHistory.length === 0) return;
      const ctx = maskCanvas.getContext("2d");
      const previous = state.maskHistory.pop();
      ctx.putImageData(previous, 0, 0);
      $("undoMaskBtn").disabled = state.maskHistory.length === 0;
    });

    $("clearMaskBtn").addEventListener("click", () => {
      if (!state.identifyPhotoDataUrl) return;
      pushMaskSnapshot();
      const ctx = maskCanvas.getContext("2d");
      ctx.clearRect(0, 0, maskCanvas.width, maskCanvas.height);
      state.hasMask = false;
    });
  }

  function updateBeforeAfterSlider(percent) {
    const clamped = Math.max(0, Math.min(100, Number(percent)));
    $("baBeforeWrap").style.clipPath = `inset(0 ${100 - clamped}% 0 0)`;
    $("baHandle").style.left = `${clamped}%`;
  }

  async function runReconstruction() {
    if (!state.identifyPhotoDataUrl) return;

    const btn = $("reconstructBtn");
    const loader = $("reconstructLoader");
    const progressBar = $("reconstructProgressBar");
    const progressLabel = $("reconstructProgressLabel");
    const stepItems = document.querySelectorAll("#reconstructProgressSteps li");

    btn.disabled = true;
    loader.classList.remove("hidden");
    $("stepCard4").classList.add("hidden");
    $("stepCard5").classList.add("hidden");
    updateStepper(3);

    const stages = [
      { label: "Validating image & mask layer...", pct: 24 },
      { label: "Analyzing occluded facial landmarks...", pct: 52 },
      { label: "Synthesizing reconstruction estimate...", pct: 80 },
      { label: "Preparing comparison output...", pct: 100 },
    ];

    stepItems.forEach((li) => li.classList.remove("active", "done"));

    // Export mask layer for mock API contract
    const maskDataUrl = $("maskCanvas").toDataURL("image/png");

    // Start mock API request in parallel with progress animation
    const apiPromise = window.reconstructFace(state.identifyPhotoDataUrl, maskDataUrl);

    for (let i = 0; i < stages.length; i++) {
      if (i > 0) stepItems[i - 1].classList.replace("active", "done");
      stepItems[i].classList.add("active");
      progressLabel.textContent = stages[i].label;
      progressBar.style.width = `${stages[i].pct}%`;
      await new Promise((r) => setTimeout(r, 340));
    }

    const result = await apiPromise;
    stepItems[stages.length - 1].classList.replace("active", "done");

    state.reconstructedDataUrl = result.reconstructedImage;

    $("compareOriginalImg").src = state.identifyPhotoDataUrl;
    $("compareReconstructedImg").src = result.reconstructedImage;
    $("baBeforeImg").src = state.identifyPhotoDataUrl;
    $("baAfterImg").src = result.reconstructedImage;
    $("reconstructModeBadge").textContent = result.mode || "Demo mode";

    $("baRange").value = "50";
    updateBeforeAfterSlider(50);

    loader.classList.add("hidden");
    btn.disabled = false;

    $("stepCard4").classList.remove("hidden");
    $("stepCard5").classList.remove("hidden");
    $("candidatesGrid").innerHTML = "";
    $("noMatchBanner").classList.add("hidden");

    updateStepper(4);
    showToast("Reconstruction complete (Demo mode).");
    $("stepCard4").scrollIntoView({ behavior: "smooth", block: "nearest" });
  }

  async function runMatching() {
    if (!state.reconstructedDataUrl) return;

    const btn = $("matchBtn");
    const loader = $("matchLoader");
    const grid = $("candidatesGrid");
    const noMatchBanner = $("noMatchBanner");

    btn.disabled = true;
    loader.classList.remove("hidden");
    grid.innerHTML = "";
    noMatchBanner.classList.add("hidden");

    try {
      const simulateLowScore = $("simulateLowScore").checked;
      const result = await window.matchFace(
        state.reconstructedDataUrl,
        state.identifyPhotoDataUrl,
        { simulateLowScore }
      );

      const threshold = result.threshold != null ? result.threshold : state.matchThreshold;
      const isReliable = result.reliable != null ? result.reliable : result.bestScore >= threshold;

      if (result.demoMode || result.notice) {
        const demoBox = document.createElement("div");
        demoBox.className = "no-match-banner";
        demoBox.setAttribute("role", "status");
        demoBox.style.gridColumn = "1 / -1";
        demoBox.innerHTML = `
          <div>
            <strong>Demo mode &mdash; no reconstruction is running</strong>
            <p>${escapeHtml(result.notice || "Candidates are ranked by the original photo score only.")}</p>
          </div>
        `;
        grid.appendChild(demoBox);
      }

      if (!result.candidates.length || !isReliable) {
        const bannerTitle = noMatchBanner.querySelector("strong");
        const bannerText = noMatchBanner.querySelector("p");
        if (bannerTitle) {
          bannerTitle.textContent = "Low confidence - needs DNA confirmation";
        }
        if (bannerText) {
          bannerText.textContent = `The highest ${result.demoMode ? "original" : "combined"} score is below ${threshold}%. Treat these top 5 candidates as leads only and confirm with DNA, fingerprint or dental records.`;
        }
        noMatchBanner.classList.remove("hidden");
      }

      if (result.lowConfidenceAlignment && result.alignmentWarnings && result.alignmentWarnings.length) {
        const warnBox = document.createElement("div");
        warnBox.className = "no-match-banner";
        warnBox.setAttribute("role", "alert");
        warnBox.style.gridColumn = "1 / -1";
        warnBox.innerHTML = `
          <div>
            <strong>Low-confidence alignment</strong>
            <p>${escapeHtml(result.alignmentWarnings.join(" · "))}. Treat similarity scores with extra caution.</p>
          </div>
        `;
        grid.appendChild(warnBox);
      }

      result.candidates.forEach((candidate, idx) => {
        const card = document.createElement("article");
        const isLow = candidate.score < threshold;
        card.className = `candidate-card${idx === 0 && !isLow ? " top-rank" : ""}`;
        const lowClass = isLow ? " low" : "";
        const combinedText = candidate.scoreCombined != null ? `${candidate.scoreCombined}%` : "N/A (Demo)";
        const reconText = candidate.scoreReconstructed != null ? `${candidate.scoreReconstructed}%` : "N/A (Demo)";
        const origText = candidate.scoreOriginal != null ? `${candidate.scoreOriginal}%` : "—";
        const labelText =
          candidate.confidenceLabel || (isLow ? "Low confidence - needs DNA confirmation" : "");

        card.innerHTML = `
          <div class="candidate-img-wrap">
            <img src="${escapeHtml(candidate.photo)}" alt="${escapeHtml(candidate.name)} avatar" />
            <span class="rank-badge">#${idx + 1}</span>
          </div>
          <div class="candidate-body">
            <h4 class="candidate-name">${escapeHtml(candidate.name)}</h4>
            <span class="person-id">${escapeHtml(candidate.id)}</span>
            <div class="score-row">
              <span class="muted-text">${result.demoMode ? "Score (Original only)" : "Combined"}</span>
              <span class="score-value">${escapeHtml(candidate.score)}%</span>
            </div>
            <div class="score-row"><span class="muted-text">Combined</span><span class="mono">${escapeHtml(combinedText)}</span></div>
            <div class="score-row"><span class="muted-text">Original</span><span class="mono">${escapeHtml(origText)}</span></div>
            <div class="score-row"><span class="muted-text">Reconstructed</span><span class="mono">${escapeHtml(reconText)}</span></div>
            <div class="score-bar-track" role="progressbar" aria-valuenow="${escapeHtml(candidate.score)}" aria-valuemin="0" aria-valuemax="100">
              <div class="score-bar-fill${lowClass}" style="width: ${escapeHtml(candidate.score)}%"></div>
            </div>
            ${labelText ? `<span class="status-badge status-pending" style="margin-top:6px;font-size:0.7rem;">${escapeHtml(labelText)}</span>` : ""}
          </div>
        `;
        grid.appendChild(card);
      });

      updateStepper(5);
      showToast(
        !isReliable
          ? `Low confidence - needs DNA confirmation (best score < ${threshold}%).`
          : `Top ${result.candidates.length} candidates ranked.`
      );
    } catch (err) {
      showToast(err.message || "Matching failed.", "error");
    } finally {
      loader.classList.add("hidden");
      btn.disabled = false;
    }
  }

  function initIdentifySection() {
    setupDropzone({
      zoneEl: $("identifyDropzone"),
      inputEl: $("identifyPhotoInput"),
      emptyEl: $("identifyDropzoneEmpty"),
      previewEl: $("identifyDropzonePreview"),
      previewImgEl: $("identifyPreviewImg"),
      metaEl: $("identifyPreviewMeta"),
      clearBtnEl: $("clearIdentifyPhoto"),
      errorEl: $("identifyPhotoError"),
      onSelect: (dataUrl) => {
        state.identifyPhotoDataUrl = dataUrl;
        loadImageIntoCanvases(dataUrl);
      },
      onClear: clearIdentifyWorkflow,
    });

    initCanvasTools();

    $("reconstructBtn").addEventListener("click", runReconstruction);
    $("matchBtn").addEventListener("click", runMatching);
    $("baRange").addEventListener("input", (e) => {
      updateBeforeAfterSlider(e.target.value);
    });
  }

  /* -------------------- SECTION 3: HISTORY -------------------- */
  function statusClass(status) {
    if (status === "Confirmed") return "status-confirmed";
    if (status === "Rejected") return "status-rejected";
    return "status-pending";
  }

  async function loadHistory() {
    const tbody = $("historyTableBody");
    const rows = await window.getHistory();
    $("historyCount").textContent = String(rows.length);

    tbody.innerHTML = rows
      .map(
        (row) => `
        <tr>
          <td class="mono">${escapeHtml(row.caseId)}</td>
          <td>${escapeHtml(row.date)}</td>
          <td>${escapeHtml(row.topCandidate)}</td>
          <td class="mono">${escapeHtml(row.score)}%</td>
          <td>
            <span class="status-badge ${statusClass(row.status)}">
              ${escapeHtml(row.status)}
            </span>
          </td>
          <td>
            <div style="display:flex;gap:6px;flex-wrap:wrap;">
              <button type="button" class="btn btn-secondary" style="padding:5px 10px;font-size:0.76rem;" data-case-id="${escapeHtml(row.caseId)}" data-set-status="Confirmed" ${row.status === "Confirmed" ? "disabled" : ""}>Confirm</button>
              <button type="button" class="btn-danger-ghost" style="padding:5px 10px;font-size:0.76rem;" data-case-id="${escapeHtml(row.caseId)}" data-set-status="Rejected" ${row.status === "Rejected" ? "disabled" : ""}>Reject</button>
            </div>
          </td>
        </tr>
      `
      )
      .join("");

    tbody.querySelectorAll("[data-set-status]").forEach((btn) => {
      btn.addEventListener("click", async () => {
        const caseId = btn.dataset.caseId;
        const newStatus = btn.dataset.setStatus;
        btn.disabled = true;
        try {
          await window.updateCaseStatus(caseId, newStatus);
          showToast(`Case ${caseId} marked as ${newStatus}.`);
          loadHistory();
        } catch (err) {
          showToast(err.message || "Could not update case status.", "error");
          btn.disabled = false;
        }
      });
    });
  }

  async function loadBackendHealth() {
    if (typeof window.getHealth !== "function") return;
    try {
      const health = await window.getHealth();
      if (health && health.matching_threshold != null) {
        state.matchThreshold =
          health.matching_threshold_percent != null
            ? Number(health.matching_threshold_percent)
            : Math.round(Number(health.matching_threshold) * 100);
      }
      const toggleLabel = document.querySelector(".toggle-control span");
      if (toggleLabel) {
        toggleLabel.textContent = `Threshold: ${state.matchThreshold}% (from /health)`;
      }
    } catch (_) {
      // Backend offline; keep default threshold
    }
  }

  /* -------------------- BOOT -------------------- */
  document.addEventListener("DOMContentLoaded", () => {
    loadBackendHealth();
    initNavigation();
    initDatabaseSection();
    initIdentifySection();
    loadHistory();
  });
})();
