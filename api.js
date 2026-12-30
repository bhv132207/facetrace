/**
 * FaceTrace API Client (Connected to FastAPI Backend)
 *
 * Keeps the exact same interface expected by app.js so the UI design stays unchanged.
 * Uses relative URLs when served by FastAPI, or http://127.0.0.1:8000 if opened via file://.
 */

(function (global) {
  "use strict";

  // Allow connecting local frontend to a remote Colab GPU URL via ?api=https://... or localStorage
  const params = new URLSearchParams((global.location && global.location.search) || "");
  const paramApi = params.get("api");
  if (paramApi) {
    try {
      global.localStorage.setItem("facetrace_api_base", paramApi.replace(/\/+$/, ""));
    } catch (_) {
      // ignore storage errors
    }
  }
  const savedApi = (() => {
    try {
      return global.localStorage.getItem("facetrace_api_base") || "";
    } catch (_) {
      return "";
    }
  })();

  const API_BASE =
    global.FACETRACE_API_BASE ||
    savedApi ||
    (global.location && global.location.protocol.startsWith("http")
      ? ""
      : "http://127.0.0.1:8000");

  let lastCaseId = null;

  function resolveUrl(path) {
    if (!path) return "";
    if (path.startsWith("data:") || path.startsWith("http://") || path.startsWith("https://")) {
      return path;
    }
    return API_BASE + path;
  }

  function dataUrlToBlob(dataUrl) {
    const [header, base64Data] = dataUrl.split(",");
    const mimeMatch = header.match(/data:([^;]+);/);
    const mime = mimeMatch ? mimeMatch[1] : "image/png";
    const binary = atob(base64Data);
    const bytes = new Uint8Array(binary.length);
    for (let i = 0; i < binary.length; i++) {
      bytes[i] = binary.charCodeAt(i);
    }
    return new Blob([bytes], { type: mime });
  }

  async function parseError(response) {
    try {
      const body = await response.json();
      if (body && body.detail) return body.detail;
    } catch (_) {
      // Fallback below
    }
    return `Request failed (${response.status} ${response.statusText})`;
  }

  /**
   * GET /health
   */
  async function getHealth() {
    const res = await fetch(`${API_BASE}/health`);
    if (!res.ok) throw new Error(await parseError(res));
    return res.json();
  }

  /**
   * GET /people?q=...
   */
  async function getPeople(query) {
    const q = encodeURIComponent(String(query || "").trim());
    const url = `${API_BASE}/people${q ? `?q=${q}` : ""}`;
    const res = await fetch(url);
    if (!res.ok) throw new Error(await parseError(res));
    const data = await res.json();
    return data.map((p) => ({
      ...p,
      photo: resolveUrl(p.photo),
    }));
  }

  /**
   * POST /people (multipart/form-data)
   */
  async function addPerson(person) {
    const form = new FormData();
    form.append("name", String(person.name || "").trim());
    form.append("id", String(person.id || "").trim());
    form.append("age", String(person.age));
    form.append("gender", String(person.gender || "").trim());

    if (person.photo && String(person.photo).startsWith("data:")) {
      const blob = dataUrlToBlob(person.photo);
      const ext = blob.type === "image/png" ? "png" : "jpg";
      form.append("photo", blob, `${person.id || "person"}.${ext}`);
    }

    const res = await fetch(`${API_BASE}/people`, {
      method: "POST",
      body: form,
    });
    if (!res.ok) throw new Error(await parseError(res));
    const saved = await res.json();
    return {
      ...saved,
      photo: resolveUrl(saved.photo),
    };
  }

  /**
   * DELETE /people/{id}
   */
  async function deletePerson(id) {
    const res = await fetch(`${API_BASE}/people/${encodeURIComponent(id)}`, {
      method: "DELETE",
    });
    if (!res.ok) throw new Error(await parseError(res));
    return res.json();
  }

  /**
   * POST /reconstruct (background job) + poll GET /reconstruct/{case_id}
   */
  async function reconstructFace(imageDataUrl, maskDataUrl) {
    const form = new FormData();
    const imgBlob = dataUrlToBlob(imageDataUrl);
    const imgExt = imgBlob.type === "image/png" ? "png" : "jpg";
    form.append("image", imgBlob, `damaged.${imgExt}`);

    if (maskDataUrl && String(maskDataUrl).startsWith("data:")) {
      const maskBlob = dataUrlToBlob(maskDataUrl);
      form.append("mask", maskBlob, "mask.png");
    }

    const startRes = await fetch(`${API_BASE}/reconstruct`, {
      method: "POST",
      body: form,
    });
    if (!startRes.ok) throw new Error(await parseError(startRes));
    const job = await startRes.json();
    lastCaseId = job.case_id;

    // Poll real backend job progress until complete or error
    let status = job;
    for (let attempt = 0; attempt < 120; attempt++) {
      await new Promise((r) => setTimeout(r, 350));
      const pollRes = await fetch(`${API_BASE}/reconstruct/${encodeURIComponent(job.case_id)}`);
      if (!pollRes.ok) throw new Error(await parseError(pollRes));
      status = await pollRes.json();
      if (status.status === "Ready to Match" || status.status === "Error") {
        break;
      }
    }

    if (status.status === "Error") {
      throw new Error(status.progress_step || "Reconstruction failed.");
    }

    return {
      caseId: status.case_id,
      reconstructedImage: resolveUrl(status.reconstructed_image),
      guesses: (status.guesses || []).map(resolveUrl),
      mode: status.mode || "Demo mode",
      label: status.label || "AI-generated estimate",
      progress: status.progress,
      progressStep: status.progress_step,
    };
  }

  /**
   * POST /match
   */
  async function matchFace(reconstructed, original, options) {
    void reconstructed;
    void original;
    const caseId = (options && options.caseId) || lastCaseId;
    if (!caseId) {
      throw new Error("No active case ID. Please run reconstruction first.");
    }

    const res = await fetch(`${API_BASE}/match`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ case_id: caseId }),
    });
    if (!res.ok) throw new Error(await parseError(res));
    const data = await res.json();

    return {
      caseId: data.case_id,
      demoMode: Boolean(data.demo_mode),
      rankingMethod: data.ranking_method,
      notice: data.notice || null,
      candidates: (data.candidates || []).map((c) => ({
        ...c,
        photo: resolveUrl(c.photo),
        scoreCombined: c.score_combined,
        scoreReconstructed: c.score_reconstructed,
        scoreOriginal: c.score_original,
        confidenceLabel: c.confidence_label || null,
      })),
      bestScore: data.best_score,
      threshold: data.threshold,
      reliable: data.reliable,
      message: data.message,
      lowConfidenceAlignment: Boolean(data.low_confidence_alignment),
      alignmentWarnings: data.alignment_warnings || [],
      disclaimer: data.disclaimer,
    };
  }

  /**
   * GET /history
   */
  async function getHistory() {
    const res = await fetch(`${API_BASE}/history`);
    if (!res.ok) throw new Error(await parseError(res));
    const rows = await res.json();
    return rows.map((r) => ({
      caseId: r.case_id,
      date: r.date,
      topCandidate: r.top_candidate,
      score: r.score,
      scoreReconstructed: r.score_reconstructed,
      scoreOriginal: r.score_original,
      status: r.status,
      mode: r.mode,
    }));
  }

  /**
   * PATCH /history/{case_id}/status
   */
  async function updateCaseStatus(caseId, status) {
    const res = await fetch(`${API_BASE}/history/${encodeURIComponent(caseId)}/status`, {
      method: "PATCH",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ status }),
    });
    if (!res.ok) throw new Error(await parseError(res));
    return res.json();
  }

  global.getHealth = getHealth;
  global.getPeople = getPeople;
  global.addPerson = addPerson;
  global.deletePerson = deletePerson;
  global.reconstructFace = reconstructFace;
  global.matchFace = matchFace;
  global.getHistory = getHistory;
  global.updateCaseStatus = updateCaseStatus;
  global.FACETRACE_ACTIVE_API = API_BASE;
})(window);
