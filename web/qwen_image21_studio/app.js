(() => {
  "use strict";

  const DOCUMENT_KEY = "cogni.image21_studio.document_id";
  const MODEL_KEY = "cogni.image21_studio.model";
  const POLL_DELAY_MS = 900;
  const MAX_MASK_PIXELS = 16_777_216;
  const MAX_MASK_SIDE = 4096;
  const MAX_MASK_FILE_BYTES = 64 * 1024 * 1024;
  const MAX_SEGMENTATION_POINTS = 16;

  const byId = (id) => document.getElementById(id);
  const ui = {
    connection: byId("connection-status"), newImage: byId("new-image-button"), undo: byId("undo-button"), redo: byId("redo-button"), download: byId("download-button"),
    canvasTitle: byId("canvas-title"), documentNumber: byId("document-number"), canvasToolbar: byId("canvas-toolbar"), canvasFooter: byId("canvas-footer"), canvasViewport: byId("canvas-viewport"),
    emptyStage: byId("empty-stage"), imageStage: byId("image-stage"), sourceCanvas: byId("source-canvas"), maskOverlay: byId("mask-overlay"), segmentationPreview: byId("segmentation-preview"), windowOverlay: byId("window-overlay"), resultImage: byId("result-image"),
    imageDimensions: byId("image-dimensions"), maskStateLabel: byId("mask-state-label"), jobOverlay: byId("job-overlay"), jobKicker: byId("job-kicker"), jobTitle: byId("job-title"), jobDetail: byId("job-detail"), jobProgressFill: byId("job-progress-fill"), jobProgressLabel: byId("job-progress-label"),
    dropOverlay: byId("drop-overlay"), note: byId("canvas-note"), historyStrip: byId("history-strip"), revisionLabel: byId("revision-label"), revisionChip: byId("revision-chip"),
    sourceView: byId("source-view-button"), resultView: byId("result-view-button"), modelSelect: byId("model-select"), modelReady: byId("model-ready"), modelDescription: byId("model-description"),
    createSection: byId("create-section"), editSection: byId("edit-section"), contextSection: byId("context-section"), promptEditSection: byId("prompt-edit-section"),
    generationPrompt: byId("generation-prompt"), generationWidth: byId("generation-width"), generationHeight: byId("generation-height"), generationSize: byId("generation-size"), generationSizeLabel: byId("generation-size-label"), generationDimensions: byId("generation-dimensions"), generationSeed: byId("generation-seed"), generationSteps: byId("generation-steps"), generationStepsValue: byId("generation-steps-value"), generationPreview: byId("generation-preview"), generateButton: byId("generate-button"), generateActionLabel: byId("generate-action-label"), generateNote: byId("generate-capability-note"),
    generationContextPreview: byId("generation-context-preview"), generationContextButton: byId("preview-generation-context"), generationContextStatus: byId("generation-context-status"), generationContextResult: byId("generation-context-result"),
    previewAction: byId("preview-action"), previewActionTitle: byId("preview-action-title"), previewActionDetail: byId("preview-action-detail"), resumePreviewButton: byId("resume-preview-button"),
    paintTool: byId("paint-tool"), eraseTool: byId("erase-tool"), clearMask: byId("clear-mask-button"), brushSize: byId("brush-size"), brushSizeValue: byId("brush-size-value"), importMask: byId("import-mask-button"), maskHint: byId("mask-hint"),
    useModelPixels: byId("use-model-pixels"),
    fringePreview: byId("fringe-preview-button"), fringeApply: byId("fringe-apply-button"),
    surroundingsPreview: byId("surroundings-preview-button"),
    fringeCancel: byId("fringe-cancel-button"), fringeStatus: byId("fringe-status"),
    samModeButton: byId("sam-mode-button"), samModeLabel: byId("sam-mode-label"), samPanel: byId("sam-panel"), samPositive: byId("sam-positive-button"), samNegative: byId("sam-negative-button"), samStatus: byId("sam-selection-status"), samPreview: byId("sam-preview-button"), samApply: byId("sam-apply-button"), samReset: byId("sam-reset-button"), samCancel: byId("sam-cancel-button"),
    samEdgeControls: byId("sam-edge-controls"), samEdgeRefine: byId("sam-edge-refine"), samEdgeRadius: byId("sam-edge-radius"), samEdgeWidth: byId("sam-edge-width"),
    samHairOption: byId("sam-hair-option"), samHairMatte: byId("sam-hair-matte"),
    boundsGrid: byId("bounds-grid"), windowX: byId("window-x"), windowY: byId("window-y"), windowWidth: byId("window-width"), windowHeight: byId("window-height"), windowHint: byId("window-hint"),
    editPrompt: byId("edit-prompt"), editSeed: byId("edit-seed"), editSteps: byId("edit-steps"), editButton: byId("edit-button"), editNote: byId("edit-capability-note"),
    editContextPreview: byId("edit-context-preview"), editContextButton: byId("preview-edit-context"), editContextStatus: byId("edit-context-status"), editContextResult: byId("edit-context-result"),
    referenceSection: byId("edit-reference"), addReference: byId("add-reference-button"), referenceFile: byId("reference-file"),
    referenceList: byId("reference-list"), referenceTemplate: byId("reference-template"), referenceHint: byId("reference-hint"),
    uploadButton: byId("upload-button"), imageFile: byId("image-file"), maskFile: byId("mask-file"), toast: byId("toast")
  };

  let statusPayload = null;
  let models = [];
  let selectedModelId = null;
  let rememberedFlexibleEditSteps = 40;
  let documentState = null;
  let sourceImage = null;
  let compareImage = null;
  let maskPixels = null;
  let maskReferences = null;
  const editReferences = [];
  let editReferencesVersion = 0;
  let referenceFileIndex = 0;
  let maskWidth = 0;
  let maskHeight = 0;
  let maskVersion = 0;
  let submittedMaskVersion = null;
  let fringePreview = null;
  let segmentationAvailable = false;
  let samMode = false;
  let samPointLabel = 1;
  let samPoints = [];
  let samPreviewPixels = null;
  let samRefinedPixels = null;
  let samMatte = null;
  let samPreviewEmpty = false;
  let samStatusMessage = "No points yet. Add at least one include point.";
  let samStatusError = false;
  let samPending = false;
  let samController = null;
  let samRequestSequence = 0;
  let windowMode = "auto";
  let tool = "paint";
  let brushSize = 42;
  let currentView = "input";
  let pendingInputUrl = null;
  let pollTimer = null;
  let polling = false;
  let requestBusy = false;
  let toastTimer = null;
  let noteTimer = null;
  let renderSequence = 0;
  let contextPreviewSequence = 0;
  let contextPreviewPending = null;
  const contextPreviewRecords = { generation: null, edit: null };
  const contextPreviewMessages = { generation: "", edit: "" };
  const contextPreviewMessageKeys = { generation: null, edit: null };
  const enhancerUi = {
    button: byId("enhance-prompt-button"), restore: byId("restore-prompt-button"),
    status: byId("enhancer-status"), panel: byId("enhancer-draft"), draft: byId("enhanced-prompt"),
    use: byId("use-prompt-button"), discard: byId("discard-prompt-button")
  };
  let enhancerPending = null;
  let enhancerDraft = null;
  let enhancerRestore = null;
  let enhancerMessage = "";
  let enhancerError = false;
  let enhancerEpoch = 0;

  const safeStorage = {
    get(key) { try { return localStorage.getItem(key); } catch (_) { return null; } },
    set(key, value) { try { localStorage.setItem(key, value); } catch (_) { /* The active page still works without browser storage. */ } },
    remove(key) { try { localStorage.removeItem(key); } catch (_) { /* The active page still works without browser storage. */ } }
  };

  function escapeError(error) {
    const message = error && error.message ? error.message : String(error || "Unknown error");
    return message.length > 500 ? `${message.slice(0, 497)}…` : message;
  }

  function showToast(message, kind) {
    ui.toast.textContent = message;
    ui.toast.classList.toggle("is-error", kind === "error");
    ui.toast.hidden = false;
    if (toastTimer) window.clearTimeout(toastTimer);
    toastTimer = window.setTimeout(() => { ui.toast.hidden = true; }, kind === "error" ? 7000 : 3600);
  }

  function showNote(message, kind) {
    ui.note.textContent = message;
    ui.note.className = `canvas-note${kind === "success" ? " is-success" : ""}`;
    ui.note.hidden = !message;
    if (noteTimer) window.clearTimeout(noteTimer);
    if (message && kind !== "error") noteTimer = window.setTimeout(() => { ui.note.hidden = true; }, 4600);
  }

  function setConnection(kind, message) {
    ui.connection.classList.toggle("is-online", kind === "online");
    ui.connection.classList.toggle("is-error", kind === "error");
    ui.connection.querySelector("span").textContent = message;
  }

  async function requestJson(path, options) {
    const response = await fetch(path, Object.assign({
      cache: "no-store",
      credentials: "same-origin",
      headers: { Accept: "application/json" }
    }, options || {}));
    const raw = await response.text();
    let payload = null;
    if (raw) {
      try { payload = JSON.parse(raw); }
      catch (_) { payload = { error: raw }; }
    }
    if (!response.ok) {
      const error = new Error(payload && (payload.error || payload.message) ? String(payload.error || payload.message) : `Request failed (${response.status})`);
      error.status = response.status;
      throw error;
    }
    if (!payload || typeof payload !== "object") throw new Error("The local studio returned an invalid response.");
    return payload;
  }

  function jsonOptions(method, body) {
    return { method, headers: { "Content-Type": "application/json", Accept: "application/json" }, body: JSON.stringify(body) };
  }

  function statusModels(payload) {
    const input = payload && payload.models;
    if (Array.isArray(input)) return input.map((item) => typeof item === "string" ? { id: item, label: item, available: true } : item).filter((item) => item && typeof item.id === "string");
    if (input && typeof input === "object") return Object.keys(input).map((id) => {
      const value = input[id];
      return typeof value === "object" && value ? Object.assign({ id }, value) : { id, label: id, available: Boolean(value) };
    });
    return [];
  }

  async function loadStatus() {
    try {
      statusPayload = await requestJson("/api/status", { method: "GET" });
      contextPreviewRecords.generation = null;
      contextPreviewRecords.edit = null;
      contextPreviewMessages.generation = "";
      contextPreviewMessages.edit = "";
      contextPreviewMessageKeys.generation = null;
      contextPreviewMessageKeys.edit = null;
      models = statusModels(statusPayload);
      const available = models.filter((model) => model.available !== false);
      const savedModel = safeStorage.get(MODEL_KEY);
      const preferred = savedModel && models.find((model) => model.id === savedModel && model.available !== false);
      const serverDefault = models.find((model) => model.id === statusPayload.default_model && model.available !== false);
      selectedModelId = (preferred || serverDefault || available[0] || models[0] || {}).id || null;
      renderModelOptions();
      setConnection("online", "Local studio connected");
      ui.modelReady.classList.add("is-ready");
      ui.modelReady.querySelector("span").textContent = available.length ? `${available.length} ready` : "No model ready";
      updateUi();
    } catch (error) {
      statusPayload = null;
      models = [];
      selectedModelId = null;
      renderModelOptions();
      setConnection("error", "Studio unavailable");
      ui.modelReady.classList.remove("is-ready");
      ui.modelReady.querySelector("span").textContent = "Offline";
      ui.modelDescription.textContent = "Could not read local model status. Refresh after the studio is running.";
      showNote(escapeError(error), "error");
      updateUi();
    }
  }

  async function loadSegmentationCapability() {
    try {
      const payload = await requestJson("/api/segmentation", { method: "GET" });
      segmentationAvailable = payload.available === true;
    } catch (_) {
      // Older local studio servers simply hide the optional segmentation workflow.
      segmentationAvailable = false;
    }
    if (!segmentationAvailable) resetSamState(true);
    updateUi();
  }

  function renderModelOptions() {
    ui.modelSelect.replaceChildren();
    if (!models.length) {
      const option = document.createElement("option");
      option.value = "";
      option.textContent = "No model status available";
      ui.modelSelect.append(option);
      ui.modelSelect.disabled = true;
      return;
    }
    for (const model of models) {
      const option = document.createElement("option");
      option.value = model.id;
      const title = model.label || model.name || model.id;
      option.textContent = model.available === false ? `${title} · unavailable` : title;
      option.disabled = model.available === false;
      ui.modelSelect.append(option);
    }
    if (selectedModelId && models.some((model) => model.id === selectedModelId)) ui.modelSelect.value = selectedModelId;
    ui.modelSelect.disabled = !models.some((model) => model.available !== false) || requestBusy || isRunning();
    updateModelDetails();
  }

  function selectedModel() {
    return models.find((model) => model.id === selectedModelId) || null;
  }

  function updateModelDetails() {
    const model = selectedModel();
    if (!model) {
      ui.modelDescription.textContent = "Model capabilities load from the local server.";
      return;
    }
    const caps = [];
    if (model.can_generate) caps.push("prompt generation");
    if (model.can_edit) caps.push("masked edits");
    ui.modelDescription.textContent = model.description || (model.available === false ? "This model is not available in the local studio." : caps.length ? `Supports ${caps.join(" and ")}.` : "No generation capabilities are available.");
    const fixedWidth = positiveInteger(model.fixed_width);
    const fixedHeight = positiveInteger(model.fixed_height);
    const fixedSteps = positiveInteger(model.fixed_steps);
    const dimensionMultiple = positiveInteger(model.dimension_multiple) || 1;
    const minimumDimension = positiveInteger(model.min_dimension) || 64;
    const maximumDimension = positiveInteger(model.max_dimension) || 2048;
    const minimumSteps = positiveInteger(model.steps_min) || 2;
    const maximumSteps = positiveInteger(model.steps_max) || 100;
    const squareSizes = Array.isArray(model.generation_sizes) ? model.generation_sizes : [];
    ui.generationSizeLabel.hidden = !squareSizes.length;
    ui.generationDimensions.hidden = Boolean(squareSizes.length);
    setNumericConstraints(ui.generationWidth, fixedWidth || minimumDimension, fixedWidth || maximumDimension, fixedWidth || dimensionMultiple, fixedWidth);
    setNumericConstraints(ui.generationHeight, fixedHeight || minimumDimension, fixedHeight || maximumDimension, fixedHeight || dimensionMultiple, fixedHeight);
    if (fixedWidth) ui.generationWidth.value = String(fixedWidth);
    else ui.generationWidth.value = String(clampDimension(ui.generationWidth.value, minimumDimension, maximumDimension, dimensionMultiple));
    if (fixedHeight) ui.generationHeight.value = String(fixedHeight);
    else ui.generationHeight.value = String(clampDimension(ui.generationHeight.value, minimumDimension, maximumDimension, dimensionMultiple));
    setNumericConstraints(ui.generationSteps, fixedSteps || minimumSteps, fixedSteps || maximumSteps, 1, fixedSteps);
    if (fixedSteps) ui.generationSteps.value = String(fixedSteps);
    else ui.generationSteps.value = String(clampNumber(ui.generationSteps.value, minimumSteps, maximumSteps, 36));
    ui.generationStepsValue.value = ui.generationSteps.value;
    const fixedEditSteps = fixedSteps;
    setNumericConstraints(ui.editSteps, fixedEditSteps || minimumSteps, fixedEditSteps || maximumSteps, 1, fixedEditSteps);
    ui.editSteps.value = String(fixedEditSteps || clampNumber(rememberedFlexibleEditSteps, minimumSteps, maximumSteps, 40));
    ui.generationWidth.disabled = Boolean(fixedWidth);
    ui.generationHeight.disabled = Boolean(fixedHeight);
    ui.generationSteps.disabled = Boolean(fixedSteps);
  }

  function positiveInteger(value) {
    const number = Number(value);
    return Number.isInteger(number) && number > 0 ? number : 0;
  }

  function setNumericConstraints(input, min, max, step, fixed) {
    input.min = String(min);
    input.max = String(max);
    input.step = String(step);
    input.disabled = Boolean(fixed);
  }

  function clampDimension(value, min, max, multiple) {
    const number = clampNumber(value, min, max, min);
    const aligned = Math.round(number / multiple) * multiple;
    return Math.max(min, Math.min(max, aligned));
  }

  function unsupportedWindowMessage(model) {
    if (!model) return "";
    if (editReferences.length > editReferenceLimit(model)) return "Remove extra references or select a model that supports them.";
    const supported = Array.isArray(model.window_modes) ? model.window_modes : null;
    if (supported && !supported.includes(windowMode)) return `This model does not support the ${windowMode} edit window. Your selection is preserved; switch models or choose a supported window.`;
    if (windowMode === "custom") {
      const bounds = readWindowBounds(false);
      if (!bounds) return "Custom edit bounds must fit inside the image.";
      const fixedWidth = positiveInteger(model.edit_window_width);
      const fixedHeight = positiveInteger(model.edit_window_height);
      if ((fixedWidth && bounds.width !== fixedWidth) || (fixedHeight && bounds.height !== fixedHeight)) {
        const dimensions = `${fixedWidth || "any"} × ${fixedHeight || "any"}`;
        return `This model requires a ${dimensions} custom edit window. Your current bounds are preserved.`;
      }
    }
    return "";
  }

  function localImageUrl(path, revision) {
    if (typeof path !== "string" || !path) return null;
    let url;
    try { url = new URL(path, window.location.origin); }
    catch (_) { throw new Error("The studio returned an invalid image URL."); }
    if (url.origin !== window.location.origin) throw new Error("The studio returned a non-local image URL; remote images are blocked.");
    if (revision !== null && revision !== undefined) url.searchParams.set("revision", String(revision));
    return url.href;
  }

  function imageUrlFromState(state) {
    return localImageUrl(state && state.image_url, state && state.revision);
  }

  function isRunning() {
    return Boolean(documentState && documentState.job && documentState.job.status === "running");
  }

  function currentPreview(state) {
    if (!state || state.revision === null || state.revision === undefined) return null;
    const preview = state.preview;
    return preview && typeof preview === "object" && String(preview.revision) === String(state.revision) ? preview : null;
  }

  function supportsResumablePreview(model) {
    if (!model || model.available === false || !model.can_generate || model.can_preview !== true) return false;
    if (model.id === "ideogram46" && Number(ui.generationSize.value) !== 512) return false;
    const fixedSteps = positiveInteger(model.fixed_steps);
    if (fixedSteps) return fixedSteps === 12;
    const minimum = positiveInteger(model.steps_min) || 2;
    const maximum = positiveInteger(model.steps_max) || 100;
    return minimum <= 12 && maximum >= 12;
  }

  function hasImage() {
    return Boolean(documentState && documentState.image_url);
  }

  function jobDescription(job) {
    if (!job) return { kicker: "WORKING LOCALLY", title: "Preparing your image", detail: "The native model is getting ready." };
    const stage = typeof job.stage === "string" && job.stage ? job.stage.replace(/[_-]+/g, " ") : "Running locally";
    if (job.status === "failed") return { kicker: "JOB FAILED", title: "The run stopped", detail: job.error || "The local model could not complete this run." };
    if (job.status === "discarded") return { kicker: "JOB DISCARDED", title: "The run was discarded", detail: job.error || "This job did not produce an image." };
    if (job.step !== undefined && job.steps !== undefined) return { kicker: "WORKING LOCALLY", title: stage, detail: `Step ${job.step} of ${job.steps}` };
    return { kicker: "WORKING LOCALLY", title: stage, detail: "The native model is creating your image." };
  }

  function updateJobUi() {
    const running = isRunning();
    ui.jobOverlay.hidden = !running;
    if (!running) return;
    const job = documentState.job;
    const copy = jobDescription(job);
    ui.jobKicker.textContent = copy.kicker;
    ui.jobTitle.textContent = copy.title;
    ui.jobDetail.textContent = copy.detail;
    const step = Number(job.step);
    const steps = Number(job.steps);
    if (Number.isFinite(step) && Number.isFinite(steps) && steps > 0) {
      const percent = Math.max(0, Math.min(100, Math.round(step / steps * 100)));
      ui.jobProgressFill.classList.remove("is-indeterminate");
      ui.jobProgressFill.style.width = `${percent}%`;
      ui.jobProgressLabel.textContent = `${percent}%`;
    } else {
      ui.jobProgressFill.classList.add("is-indeterminate");
      ui.jobProgressFill.style.width = "";
      ui.jobProgressLabel.textContent = "Waiting for progress";
    }
  }

  function resetMask(width, height) {
    const size = width * height;
    if (!Number.isSafeInteger(size) || size <= 0 || size > MAX_MASK_PIXELS) throw new Error("This image is too large for an in-browser edit mask.");
    maskWidth = width;
    maskHeight = height;
    maskPixels = new Uint8Array(size);
    maskReferences = null;
    markMaskChanged();
    renderMaskOverlay();
    updateMaskLabels();
  }

  function currentInputImage() {
    return currentView === "input" && compareImage ? compareImage : sourceImage;
  }

  function renderCanvasImage(image) {
    if (!image) return;
    const width = image.naturalWidth || image.width;
    const height = image.naturalHeight || image.height;
    const canvas = ui.sourceCanvas;
    const overlay = ui.maskOverlay;
    if (canvas.width !== width || canvas.height !== height) {
      canvas.width = width;
      canvas.height = height;
      overlay.width = width;
      overlay.height = height;
      ui.segmentationPreview.width = width;
      ui.segmentationPreview.height = height;
    }
    const context = canvas.getContext("2d", { alpha: false });
    context.clearRect(0, 0, width, height);
    context.drawImage(image, 0, 0, width, height);
    ui.sourceCanvas.setAttribute("aria-label", `Source image, ${width} by ${height} pixels`);
  }

  function renderMaskOverlay() {
    if (!maskPixels || !maskWidth || !maskHeight) return;
    if (ui.maskOverlay.width !== maskWidth || ui.maskOverlay.height !== maskHeight) {
      ui.maskOverlay.width = maskWidth;
      ui.maskOverlay.height = maskHeight;
    }
    const context = ui.maskOverlay.getContext("2d", { willReadFrequently: false });
    const data = new Uint8ClampedArray(maskPixels.length * 4);
    for (let index = 0, target = 0; index < maskPixels.length; index += 1, target += 4) {
      const coverage = ui.useModelPixels.checked && maskPixels[index] > 0 ? 255 : maskPixels[index];
      data[target] = 246;
      data[target + 1] = 112;
      data[target + 2] = 82;
      data[target + 3] = Math.round(coverage * 0.48);
    }
    context.putImageData(new ImageData(data, maskWidth, maskHeight), 0, 0);
  }

  function renderSamOverlay() {
    const canvas = ui.segmentationPreview;
    if (!maskWidth || !maskHeight) {
      const context = canvas.getContext("2d");
      context.clearRect(0, 0, canvas.width, canvas.height);
      return;
    }
    if (canvas.width !== maskWidth || canvas.height !== maskHeight) {
      canvas.width = maskWidth;
      canvas.height = maskHeight;
    }
    const context = canvas.getContext("2d");
    context.clearRect(0, 0, maskWidth, maskHeight);
    const preview = fringePreview?.additions || activeSamPreview();
    if (preview) {
      const data = new Uint8ClampedArray(preview.length * 4);
      for (let index = 0, target = 0; index < preview.length; index += 1, target += 4) {
        const coverage = preview[index];
        data[target] = 63;
        data[target + 1] = 190;
        data[target + 2] = 196;
        data[target + 3] = Math.round(coverage * (fringePreview ? 0.9 : 0.58));
      }
      context.putImageData(new ImageData(data, maskWidth, maskHeight), 0, 0);
    }
    if (!samPoints.length || samRefinedPixels || samMatte) return;
    const rect = canvas.getBoundingClientRect();
    const displayScale = rect.width > 0 ? rect.width / maskWidth : 1;
    const radius = Math.max(2, 7 / Math.max(displayScale, 0.001));
    const lineWidth = Math.max(1, 2 / Math.max(displayScale, 0.001));
    context.save();
    context.font = `bold ${Math.max(7, 10 / Math.max(displayScale, 0.001))}px sans-serif`;
    context.textAlign = "center";
    context.textBaseline = "middle";
    for (const point of samPoints) {
      const include = point.label === 1;
      context.beginPath();
      context.arc(point.x + 0.5, point.y + 0.5, radius, 0, Math.PI * 2);
      context.fillStyle = include ? "rgba(43, 139, 86, .96)" : "rgba(194, 74, 53, .96)";
      context.fill();
      context.lineWidth = lineWidth;
      context.strokeStyle = "rgba(255,255,255,.96)";
      context.stroke();
      context.fillStyle = "white";
      context.fillText(include ? "+" : "−", point.x + 0.5, point.y + 0.5);
    }
    context.restore();
  }

  function setSamStatus(message, isError) {
    samStatusMessage = message;
    samStatusError = Boolean(isError);
    ui.samStatus.textContent = message;
    ui.samStatus.classList.toggle("is-error", samStatusError);
  }

  function clearSamPreview() {
    samPreviewPixels = null;
    samRefinedPixels = null;
    samMatte = null;
    ui.samEdgeRefine.checked = false;
    ui.samHairMatte.checked = false;
    samPreviewEmpty = false;
  }

  function activeSamPreview() {
    return samMatte?.alpha || samRefinedPixels || samPreviewPixels;
  }

  function invalidateSamRequest() {
    samRequestSequence += 1;
    if (samController) {
      try { samController.abort(); } catch (_) { /* Sequence checks also reject a late response. */ }
    }
    samController = null;
    samPending = false;
  }

  function resetSamState(exitMode) {
    invalidateSamRequest();
    samPoints = [];
    clearSamPreview();
    samPointLabel = 1;
    samStatusError = false;
    samStatusMessage = "No points yet. Add at least one include point.";
    if (exitMode) samMode = false;
    renderSamOverlay();
  }

  function segmentationContext() {
    if (!documentState || !hasImage() || documentState.revision === null || documentState.revision === undefined) return null;
    const width = positiveInteger(documentState.width);
    const height = positiveInteger(documentState.height);
    if (!width || !height || width > MAX_MASK_SIDE || height > MAX_MASK_SIDE || width * height > MAX_MASK_PIXELS) return null;
    return { documentId: String(documentState.id), revision: String(documentState.revision), width, height };
  }

  function isCurrentSegmentationContext(context) {
    const current = segmentationContext();
    return Boolean(segmentationAvailable && samMode && currentView === "input" && context && current &&
      current.documentId === context.documentId && current.revision === context.revision &&
      current.width === context.width && current.height === context.height);
  }

  function invalidateSamPreview(message) {
    invalidateSamRequest();
    clearSamPreview();
    if (message) setSamStatus(message, false);
    renderSamOverlay();
  }

  function toggleSamMode() {
    if (!segmentationAvailable || !hasImage() || requestBusy || isRunning()) return;
    if (samMode) {
      resetSamState(true);
      updateUi();
      return;
    }
    if (!segmentationContext()) return;
    clearFringePreview();
    resetSamState(false);
    // Comparison mode can show the previous revision in the input canvas. SAM
    // always segments documentState.revision, so clear that temporary image and
    // route to sourceImage (the active revision) before accepting points.
    compareImage = null;
    setCurrentView("input");
    samMode = true;
    setSamStatus("Click the image to add include points. Switch to Exclude to refine.", false);
    updateUi();
  }

  function setSamPointLabel(label) {
    if (!samMode || (label !== 0 && label !== 1) || samPointLabel === label) return;
    samPointLabel = label;
    if (samPending) {
      setSamStatus("The current preview request still matches its points. Add a new point to refine it.", false);
    } else if (samPreviewPixels) {
      setSamStatus("The preview still matches its points. Add a new point to refine it.", false);
    } else if (!samPoints.length) {
      setSamStatus("No points yet. Add at least one include point.", false);
    } else {
      setSamStatus("Point mode changed. Add a point, then preview again.", false);
    }
    updateUi();
  }

  function addSamPoint(point) {
    if (!samMode || !point) return;
    if (samPoints.length >= MAX_SEGMENTATION_POINTS) {
      showToast(`SAM 3 selection supports up to ${MAX_SEGMENTATION_POINTS} points.`, "error");
      return;
    }
    invalidateSamPreview();
    samPoints.push({ x: point.x, y: point.y, label: samPointLabel });
    const includes = samPoints.filter((candidate) => candidate.label === 1).length;
    setSamStatus(includes ? `${samPoints.length} point${samPoints.length === 1 ? "" : "s"} added. Preview when ready.` : "Add at least one include point before previewing.", false);
    renderSamOverlay();
    updateUi();
  }

  function resetSamPoints() {
    if (!samMode) return;
    resetSamState(false);
    samMode = true;
    setSamStatus("Points and preview cleared. Add at least one include point.", false);
    updateUi();
  }

  async function readSamResponseBlob(response) {
    if (!response.ok) {
      const raw = await response.text();
      let payload = null;
      if (raw) {
        try { payload = JSON.parse(raw); }
        catch (_) { payload = { error: raw }; }
      }
      throw new Error(payload && (payload.error || payload.message) ? String(payload.error || payload.message) : `SAM 3 preview failed (${response.status})`);
    }
    const contentType = response.headers.get("content-type") || "";
    if (contentType && !contentType.toLowerCase().startsWith("image/png")) throw new Error("SAM 3 returned a non-PNG preview.");
    const blob = await response.blob();
    if (!blob.size || blob.size > MAX_MASK_FILE_BYTES) throw new Error("SAM 3 returned an empty or oversized preview.");
    return blob;
  }

  // A moved selection is useful for a second gesture. It is deliberately
  // distinct from the paint mask and only valid on its own immutable image.
  let dragSelection = null;

  async function segmentPixels(context, points, signal) {
    const response = await fetch(`/api/documents/${encodeURIComponent(context.documentId)}/segment`, {
      method: "POST", cache: "no-store", credentials: "same-origin",
      headers: { "Content-Type": "application/json", Accept: "image/png" },
      body: JSON.stringify({ base_revision_id: context.revision, points }), signal
    });
    const decoded = await decodeGrayscalePng(await readSamResponseBlob(response));
    if (decoded.width !== context.width || decoded.height !== context.height) {
      throw new Error(`SAM 3 preview must match the source image (${context.width} × ${context.height}).`);
    }
    return decoded.pixels;
  }

  function openDrag() {
    const context = segmentationContext();
    if (!context || byId("drag-open").disabled || !sourceImage) return;
    const { documentId, revision, width, height } = context;
    const { epoch } = documentState;
    const key = documentId + "/" + revision;
    const mask = hasPaintedMask() ? maskPixels.slice() : null;
    const cached = dragSelection?.key === key ? dragSelection.mask : null;
    globalThis.StudioDrag.open({
      w: width, h: height, src: readImagePixels(sourceImage, width, height), mask, cached,
      maxPoints: MAX_SEGMENTATION_POINTS,
      segment: segmentationAvailable ? points => segmentPixels(context, points) : null,
      async save(blob, shifted) {
        if (requestBusy || isRunning() || documentState?.id !== documentId ||
            documentState.revision !== revision || documentState.epoch !== epoch) {
          throw new Error("The document changed. Reopen the tool on the latest revision.");
        }
        requestBusy = true;
        updateUi();
        try {
          const query = new URLSearchParams({ revision, epoch: String(epoch) });
          const payload = await requestJson(`/api/documents/${encodeURIComponent(documentId)}/drag?${query}`, {
            method: "POST", headers: { "Content-Type": "image/png", Accept: "application/json" }, body: blob
          });
          pendingInputUrl = null;
          compareImage = null;
          resetMask(width, height);
          dragSelection = shifted ? { key: documentId + "/" + payload.revision, mask: shifted } : null;
          await applyDocumentState(payload, "drag");
          showNote("Movement saved. Undo restores the previous image.", "success");
        } finally {
          requestBusy = false;
          updateUi();
        }
      }
    });
  }

  async function previewSamSelection() {
    const context = segmentationContext();
    const hasIncludePoint = samPoints.some((point) => point.label === 1);
    if (!segmentationAvailable || !samMode || !context || !hasIncludePoint || samPending || requestBusy || isRunning()) return;
    invalidateSamRequest();
    const sequence = ++samRequestSequence;
    const controller = new AbortController();
    samController = controller;
    samPending = true;
    clearSamPreview();
    setSamStatus(`Requesting a preview from ${samPoints.length} point${samPoints.length === 1 ? "" : "s"}…`, false);
    const points = samPoints.map((point) => ({ x: point.x, y: point.y, label: point.label }));
    renderSamOverlay();
    updateUi();
    try {
      const pixels = await segmentPixels(context, points, controller.signal);
      let selected = 0;
      for (let index = 0; index < pixels.length; index += 1) if (pixels[index] > 0) selected += 1;
      if (sequence !== samRequestSequence || !isCurrentSegmentationContext(context)) return;
      if (!selected) {
        samPreviewEmpty = true;
        setSamStatus("No area was found. Add or move points, then preview again.", false);
      } else {
        samPreviewPixels = pixels;
        setSamStatus(`Preview ready · ${selected.toLocaleString()} selected pixels. Apply it or refine the points.`, false);
      }
      renderSamOverlay();
    } catch (error) {
      if (sequence !== samRequestSequence) return;
      if (error && error.name === "AbortError") return;
      setSamStatus(escapeError(error), true);
    } finally {
      if (sequence === samRequestSequence) {
        samPending = false;
        samController = null;
        updateUi();
      }
    }
  }

  function readImagePixels(image, width, height) {
    const canvas = document.createElement("canvas");
    canvas.width = width;
    canvas.height = height;
    const drawing = canvas.getContext("2d", { willReadFrequently: true });
    drawing.drawImage(image, 0, 0);
    return drawing.getImageData(0, 0, width, height).data;
  }

  function setFringeStatus(message) {
    ui.fringeStatus.textContent = message;
    ui.fringeStatus.hidden = !message;
  }

  function clearFringePreview() {
    if (fringePreview) {
      fringePreview = null;
      renderSamOverlay();
    }
    setFringeStatus("");
  }

  function markMaskChanged() {
    maskVersion += 1;
    clearFringePreview();
  }

  function refinementContext() {
    return {
      source: sourceImage, comparison: compareImage, mask: maskPixels, version: maskVersion,
      submitted: submittedMaskVersion, mode: windowMode,
      bounds: windowMode === "custom" ? JSON.stringify(readWindowBounds(false)) : "",
      modelPixels: ui.useModelPixels.checked
    };
  }

  function isCurrentRefinement(context) {
    const current = refinementContext();
    return Object.keys(current).every((key) => current[key] === context[key]);
  }

  function previewFringe() {
    previewRefinement("fringe");
  }

  function previewRefinement(kind) {
    const button = kind === "surroundings" ? ui.surroundingsPreview : ui.fringePreview;
    if (button.disabled || !sourceImage) return;
    clearFringePreview();
    try {
      const context = refinementContext();
      const bounds = windowMode === "custom" ? readWindowBounds(false) : null;
      const againstResult = Boolean(compareImage && maskVersion === submittedMaskVersion);
      const rgba = readImagePixels(againstResult ? compareImage : sourceImage, maskWidth, maskHeight);
      const proposal = kind === "surroundings"
        ? globalThis.StudioMaskRefinement.proposeSurroundings({
          rgba, mask: maskPixels, width: maskWidth, height: maskHeight, bounds
        })
        : globalThis.StudioMaskRefinement.proposeFringe({
          rgba, edited: againstResult ? readImagePixels(sourceImage, maskWidth, maskHeight) : null,
          mask: maskPixels, width: maskWidth, height: maskHeight, radius: 5, bounds
        });
      if (proposal.count) {
        fringePreview = { ...proposal, againstResult, kind, context };
        setFringeStatus(kind === "surroundings"
          ? `${proposal.count.toLocaleString()} pixels suggested in cyan. Inspect soft walls, shadows and nearby objects before applying.`
          : `${proposal.count.toLocaleString()} suggested pixels in cyan. Review fine edges before expanding.`);
        if (compareImage && !againstResult) setCurrentView("result");
        renderSamOverlay();
      } else {
        setFringeStatus(kind === "surroundings"
          ? "No suitable surrounding pixels found."
          : "No likely fringe found within 5 pixels of the mask.");
      }
    } catch (error) {
      setFringeStatus(escapeError(error));
    }
    updateUi();
    if (fringePreview) ui.fringeApply.focus({ preventScroll: true });
  }

  function applyFringePreview() {
    if (!fringePreview || ui.fringeApply.disabled) return;
    if (!isCurrentRefinement(fringePreview.context)) {
      clearFringePreview();
      updateUi();
      setFringeStatus("The selection changed. Preview again before applying.");
      return;
    }
    const { additions, count, againstResult, kind } = fringePreview;
    markMaskChanged();
    for (let i = 0; i < additions.length; i += 1) {
      if (!additions[i]) continue;
      const coverage = kind === "surroundings" ? Math.max(maskPixels[i], additions[i]) : 255;
      if (coverage !== maskPixels[i] && maskReferences) maskReferences[i] = -1;
      maskPixels[i] = coverage;
    }
    renderMaskOverlay();
    updateMaskLabels();
    setFringeStatus(againstResult
      ? `Updated ${count.toLocaleString()} pixels. Use Undo to retry from the input with the expanded mask.`
      : `Updated ${count.toLocaleString()} pixels in the edit mask.`);
    if (againstResult || !compareImage) setCurrentView("input");
    else updateUi();
    (kind === "surroundings" ? ui.surroundingsPreview : ui.fringePreview).focus({ preventScroll: true });
  }

  function refineSamPreview() {
    const context = segmentationContext();
    if (!isCurrentSegmentationContext(context) || !samPreviewPixels || samPending || requestBusy || isRunning()) return;
    samRefinedPixels = null;
    samMatte = null;
    if (ui.samEdgeRefine.checked || ui.samHairMatte.checked) {
      try {
        // The preview and its color references belong to the active source revision.
        const rgba = readImagePixels(sourceImage, context.width, context.height);
        const radius = Number(ui.samEdgeRadius.value);
        if (ui.samEdgeRefine.checked) {
          samRefinedPixels = globalThis.StudioMaskRefinement.refine(rgba, samPreviewPixels, context.width, context.height, radius);
          let added = 0;
          for (let index = 0; index < samRefinedPixels.length; index += 1) {
            if (samRefinedPixels[index] > 0 && samPreviewPixels[index] === 0) added += 1;
          }
          setSamStatus(`Contour preview · ${added.toLocaleString()} pixels added. Uncheck to compare.`, false);
        }
        if (ui.samHairMatte.checked) {
          const contourMask = samRefinedPixels || samPreviewPixels;
          samMatte = globalThis.StudioHairMatting.matteHairOverGarment({ rgba, width: context.width, height: context.height, contourMask });
          let mixed = 0;
          for (const reference of samMatte.references) if (reference >= 0) mixed += 1;
          if (!mixed) samMatte = null;
          setSamStatus(mixed ? `Hair matte preview · ${mixed.toLocaleString()} mixed pixels. Uncheck to compare.` : "No mixed edge pixels matched the hair matte.", false);
        }
      } catch (error) {
        samMatte = null;
        if (!samRefinedPixels) ui.samEdgeRefine.checked = false;
        ui.samHairMatte.checked = false;
        setSamStatus(escapeError(error), true);
      }
    } else {
      setSamStatus("Showing the original SAM 3 preview.", false);
    }
    renderSamOverlay();
    updateUi();
  }

  function applySamSelection() {
    const context = segmentationContext();
    if (!samPreviewPixels || samPreviewEmpty || !context || !samMode || samPending || requestBusy || isRunning()) return;
    if (maskWidth !== context.width || maskHeight !== context.height || !maskPixels) {
      resetSamState(true);
      updateUi();
      showNote("The source image changed. Create a new SAM 3 preview before applying it.", "error");
      return;
    }
    maskPixels = new Uint8Array(activeSamPreview());
    maskReferences = samMatte?.references || null;
    markMaskChanged();
    renderMaskOverlay();
    updateMaskLabels();
    resetSamState(true);
    updateUi();
    const usesMatte = maskReferences && !ui.useModelPixels.checked;
    showNote(usesMatte ? "Applied the hair matte. Paint or erase to adjust coverage." : "SAM 3 selection replaced the edit mask. Paint or erase to refine it.", "success");
  }

  function updateMaskLabels() {
    if (!maskPixels || !maskPixels.length) {
      ui.maskStateLabel.textContent = "No mask";
      return;
    }
    let selected = 0;
    for (let index = 0; index < maskPixels.length; index += 1) if (maskPixels[index] > 0) selected += 1;
    const percent = selected ? Math.round(selected / maskPixels.length * 100) : 0;
    ui.maskStateLabel.textContent = selected ? `${percent}% selected` : "No area selected";
  }

  function setCurrentView(view) {
    if (view !== "input" && samMode) resetSamState(true);
    currentView = view;
    const showInput = view === "input";
    ui.sourceView.classList.toggle("is-active", showInput);
    ui.sourceView.setAttribute("aria-pressed", String(showInput));
    ui.resultView.classList.toggle("is-active", !showInput);
    ui.resultView.setAttribute("aria-pressed", String(!showInput));
    ui.resultImage.hidden = showInput;
    ui.sourceCanvas.hidden = !showInput;
    ui.maskOverlay.hidden = !showInput || !hasImage();
    ui.windowOverlay.hidden = !showInput || windowMode !== "custom" || !hasImage();
    if (showInput) renderCanvasImage(currentInputImage());
    else if (sourceImage) {
      ui.resultImage.src = sourceImage.src;
      ui.resultImage.hidden = false;
    }
    updateWindowOverlay();
    updateUi();
  }

  function renderDocumentImage(url, width, height, options) {
    if (!url) {
      sourceImage = null;
      compareImage = null;
      updateUi();
      return Promise.resolve();
    }
    const sequence = ++renderSequence;
    return new Promise((resolve, reject) => {
      const image = new Image();
      image.onload = () => {
        if (sequence !== renderSequence) return resolve();
        const naturalWidth = image.naturalWidth || width;
        const naturalHeight = image.naturalHeight || height;
        if (width > 0 && height > 0 && (naturalWidth !== width || naturalHeight !== height)) {
          reject(new Error("Image dimensions from the studio do not match its document state."));
          return;
        }
        sourceImage = image;
        ui.resultImage.src = image.src;
        if (maskPixels && (maskWidth !== naturalWidth || maskHeight !== naturalHeight)) resetMask(naturalWidth, naturalHeight);
        if (options && options.compareUrl) {
          const comparison = new Image();
          comparison.onload = () => {
            if (sequence !== renderSequence) return resolve();
            compareImage = comparison;
            setCurrentView("result");
            updateUi();
            resolve();
          };
          comparison.onerror = () => {
            compareImage = null;
            setCurrentView("input");
            updateUi();
            resolve();
          };
          comparison.src = options.compareUrl;
          return;
        }
        compareImage = null;
        setCurrentView("input");
        updateUi();
        resolve();
      };
      image.onerror = () => {
        if (sequence !== renderSequence) return resolve();
        reject(new Error("The local image could not be loaded."));
      };
      image.src = url;
    });
  }

  async function applyDocumentState(payload, origin) {
    if (!payload || typeof payload !== "object" || payload.id === null || payload.id === undefined) throw new Error("The local studio returned an invalid document.");
    const sameDocument = documentState && String(documentState.id) === String(payload.id);
    const oldImageUrl = sameDocument ? imageUrlFromState(documentState) : null;
    const nextImageUrl = imageUrlFromState(payload);
    const oldRevision = sameDocument ? String(documentState.revision == null ? "" : documentState.revision) : null;
    const nextRevision = String(payload.revision == null ? "" : payload.revision);
    const oldDimensions = sameDocument ? `${documentState.width}x${documentState.height}` : null;
    const hadPaintedMask = sameDocument && hasPaintedMask();
    const nextDimensions = `${payload.width}x${payload.height}`;
    if (!sameDocument || oldRevision !== nextRevision || oldImageUrl !== nextImageUrl) {
      clearFringePreview();
      resetSamState(true);
      maskReferences = null;
    }
    if (!sameDocument) {
      clearEditReferences();
      ui.useModelPixels.checked = false;
      sourceImage = null;
      compareImage = null;
      pendingInputUrl = null;
      maskPixels = null;
      maskWidth = 0;
      maskHeight = 0;
      currentView = "input";
    }
    const imageChanged = oldImageUrl !== nextImageUrl || oldDimensions !== nextDimensions;
    documentState = payload;
    safeStorage.set(DOCUMENT_KEY, String(payload.id));
    setDocumentUrl(payload.id);
    if (imageChanged && nextImageUrl) {
      const compareUrl = origin === "edit-result" && pendingInputUrl && nextDimensions === oldDimensions ? pendingInputUrl : null;
      await renderDocumentImage(nextImageUrl, Number(payload.width) || 0, Number(payload.height) || 0, compareUrl ? { compareUrl } : null);
      pendingInputUrl = null;
      if (!maskPixels) resetMask(Number(payload.width), Number(payload.height));
      if (!sameDocument || oldDimensions !== nextDimensions) {
        ui.windowX.value = "0";
        ui.windowY.value = "0";
        ui.windowWidth.value = String(Number(payload.width));
        ui.windowHeight.value = String(Number(payload.height));
      }
      if (oldDimensions && oldDimensions !== nextDimensions && hadPaintedMask) {
        compareImage = null;
        setCurrentView("input");
        showToast("The output size changed; the previous mask was cleared.");
      }
    } else if (imageChanged && !nextImageUrl) {
      sourceImage = null;
      compareImage = null;
      currentView = "input";
    }
    if (payload.job && payload.job.status === "failed") showNote(payload.job.error || "Generation failed.", "error");
    else if (payload.job && payload.job.status === "discarded") showNote(payload.job.error || "The job was discarded.", "error");
    updateUi();
    schedulePolling();
  }

  function loadStoredDocument() {
    let queryId = null;
    try { queryId = new URL(window.location.href).searchParams.get("document"); }
    catch (_) { queryId = null; }
    const id = queryId || safeStorage.get(DOCUMENT_KEY);
    if (!id) return Promise.resolve();
    return requestJson(`/api/documents/${encodeURIComponent(id)}`, { method: "GET" })
      .then((payload) => applyDocumentState(payload, "restore"))
      .catch((error) => {
        safeStorage.remove(DOCUMENT_KEY);
        clearDocumentUrl();
        showNote(`The saved document could not be restored: ${escapeError(error)}`, "error");
      });
  }

  function setDocumentUrl(id) {
    try {
      const next = new URL(window.location.href);
      next.pathname = "/";
      next.search = "";
      next.searchParams.set("document", String(id));
      next.hash = "";
      window.history.replaceState({ document_id: String(id) }, "", `${next.pathname}?${next.searchParams.toString()}`);
    } catch (_) { /* A restricted History API does not block document use. */ }
  }

  function clearDocumentUrl() {
    try { window.history.replaceState({}, "", "/"); }
    catch (_) { /* A restricted History API does not block document use. */ }
  }

  function schedulePolling() {
    if (pollTimer) window.clearTimeout(pollTimer);
    pollTimer = null;
    if (!isRunning() || !documentState) return;
    pollTimer = window.setTimeout(pollDocument, POLL_DELAY_MS);
  }

  async function pollDocument() {
    if (polling || !documentState || !isRunning()) return;
    polling = true;
    try {
      const prior = documentState;
      const payload = await requestJson(`/api/documents/${encodeURIComponent(prior.id)}`, { method: "GET" });
      const finished = payload.job && payload.job.status === "succeeded" && prior.job && prior.job.status === "running";
      await applyDocumentState(payload, finished && pendingInputUrl ? "edit-result" : "poll");
      if (finished) {
        showNote("Generation complete. Your result is ready to view and download.", "success");
        if (payload.image_url && sourceImage) ui.resultView.disabled = false;
      }
    } catch (error) {
      setConnection("error", "Reconnecting");
      showNote(`Could not refresh job state: ${escapeError(error)}`, "error");
      schedulePolling();
    } finally {
      polling = false;
    }
  }

  function updateWindowOverlay() {
    if (!hasImage() || windowMode !== "custom" || !maskWidth || !maskHeight) {
      ui.windowOverlay.hidden = true;
      return;
    }
    const bounds = readWindowBounds(false);
    if (!bounds) {
      ui.windowOverlay.hidden = true;
      return;
    }
    ui.windowOverlay.style.left = `${bounds.x / maskWidth * 100}%`;
    ui.windowOverlay.style.top = `${bounds.y / maskHeight * 100}%`;
    ui.windowOverlay.style.width = `${bounds.width / maskWidth * 100}%`;
    ui.windowOverlay.style.height = `${bounds.height / maskHeight * 100}%`;
    ui.windowOverlay.hidden = currentView !== "input";
  }

  function readWindowBounds(showError) {
    const width = maskWidth || Number(documentState && documentState.width) || 0;
    const height = maskHeight || Number(documentState && documentState.height) || 0;
    const values = [ui.windowX.value, ui.windowY.value, ui.windowWidth.value, ui.windowHeight.value].map((value) => Number(value));
    const [x, y, w, h] = values;
    const valid = values.every(Number.isInteger) && width > 0 && height > 0 && x >= 0 && y >= 0 && w > 0 && h > 0 && x + w <= width && y + h <= height;
    ui.windowHint.textContent = valid ? `${width} × ${height} px image · bounds are overlaid on the canvas.` : `Bounds must stay inside the ${width} × ${height} px image.`;
    ui.windowHint.classList.toggle("is-invalid", !valid);
    if (!valid && showError) showToast("Custom edit bounds must fit within the image.", "error");
    return valid ? { x, y, width: w, height: h } : null;
  }

  function editWindowValue(showError = true) {
    if (windowMode === "auto" || windowMode === "full") return windowMode;
    const bounds = readWindowBounds(showError);
    if (!bounds) return null;
    return `${bounds.x},${bounds.y},${bounds.width},${bounds.height}`;
  }

  function hasPaintedMask() {
    if (!maskPixels) return false;
    for (let index = 0; index < maskPixels.length; index += 1) if (maskPixels[index] > 0) return true;
    return false;
  }

  function supportsContextPreview(model) {
    return Boolean(model && model.id === "qwen-image21" && model.can_preview_context === true);
  }

  function generationContextInput(model) {
    if (!model) return null;
    const prompt = ui.generationPrompt.value.trim();
    if (!prompt) return null;
    const multiple = positiveInteger(model.dimension_multiple) || 1;
    const minimum = positiveInteger(model.min_dimension) || 64;
    const maximum = positiveInteger(model.max_dimension) || 2048;
    return {
      prompt,
      width: (model.generation_sizes && positiveInteger(ui.generationSize.value)) || positiveInteger(model.fixed_width) || clampDimension(ui.generationWidth.value, minimum, maximum, multiple),
      height: (model.generation_sizes && positiveInteger(ui.generationSize.value)) || positiveInteger(model.fixed_height) || clampDimension(ui.generationHeight.value, minimum, maximum, multiple)
    };
  }

  function enhancerKey() {
    return JSON.stringify([
      enhancerEpoch, documentState?.id ?? null, documentState?.revision ?? null,
      selectedModelId, ui.generationPrompt.value, ui.generationWidth.value,
      ui.generationHeight.value, ui.generationSize.value
    ]);
  }

  function draftPrompt() {
    const text = enhancerUi.draft.value.trim();
    if (!enhancerDraft?.caption) return text;
    try {
      const caption = JSON.parse(text);
      if (!caption?.high_level_description || !Array.isArray(caption.compositional_deconstruction?.elements)) return null;
      return JSON.stringify(caption);
    } catch (_) {
      return null;
    }
  }

  function refreshEnhancer() {
    const key = enhancerKey();
    const available = statusPayload?.prompt_enhancer?.available === true;
    const model = selectedModel();
    if (enhancerPending && enhancerPending.key !== key) enhancerPending.stale = true;
    if (enhancerDraft && enhancerDraft.key !== key) enhancerDraft.stale = true;
    if (enhancerRestore && (enhancerRestore.epoch !== enhancerEpoch ||
        enhancerRestore.documentId !== (documentState?.id ?? null))) enhancerRestore = null;
    enhancerUi.button.disabled = !available || !model || model.available === false || !model.can_generate ||
      !ui.generationPrompt.value.trim() || requestBusy || isRunning() || Boolean(enhancerPending || enhancerDraft || contextPreviewPending);
    enhancerUi.panel.hidden = !enhancerDraft;
    const draft = draftPrompt();
    enhancerUi.use.disabled = !enhancerDraft || enhancerDraft.stale || !draft || requestBusy || isRunning();
    enhancerUi.restore.hidden = !enhancerRestore;
    enhancerUi.restore.disabled = Boolean(enhancerDraft || enhancerPending || requestBusy || isRunning());
    const message = enhancerPending ? "Enhancing locally… You can keep editing." :
      enhancerDraft?.stale ? "Inputs changed. Discard this suggestion and enhance again." :
      draft === null ? "Check the caption JSON, including the scene description and elements." :
      !available ? "Local enhancement unavailable." : enhancerMessage;
    enhancerUi.status.textContent = message;
    enhancerUi.status.classList.toggle("is-error", (enhancerError || draft === null) && !enhancerPending && available);
    enhancerUi.status.hidden = !message;
  }

  async function enhancePrompt() {
    const model = selectedModel();
    const input = generationContextInput(model);
    if (enhancerUi.button.disabled || !input || !model || requestBusy || isRunning()) return;
    const pending = { key: enhancerKey(), stale: false };
    enhancerPending = pending;
    enhancerMessage = "";
    enhancerError = false;
    // Keep other local model operations disabled until the request settles.
    requestBusy = true;
    updateUi();
    try {
      const result = await requestJson("/api/enhance-prompt", jsonOptions("POST", { model: model.id, ...input }));
      if (pending.stale || pending.key !== enhancerKey()) {
        enhancerMessage = "Inputs changed. Enhance again for a new suggestion.";
      } else {
        if (typeof result.prompt !== "string" || !result.prompt.trim()) throw new Error("The enhancer returned an empty prompt.");
        const caption = model.id === "ideogram46";
        enhancerUi.draft.value = caption ? JSON.stringify(JSON.parse(result.prompt), null, 2) : result.prompt;
        enhancerUi.draft.rows = caption ? 15 : 8;
        enhancerDraft = { key: pending.key, stale: false, caption };
        const elapsed = typeof result.elapsed_ms === "number" && Number.isFinite(result.elapsed_ms)
          ? ` (${(result.elapsed_ms / 1000).toFixed(1)} s)` : "";
        enhancerMessage = `Review and edit the suggestion before using it${elapsed}.`;
      }
    } catch (error) {
      enhancerMessage = `Enhancement failed: ${escapeError(error)}`;
      enhancerError = true;
    } finally {
      enhancerPending = null;
      requestBusy = false;
      updateUi();
    }
  }

  function useEnhancedPrompt() {
    const draft = draftPrompt();
    if (!enhancerDraft || enhancerDraft.stale || enhancerDraft.key !== enhancerKey() ||
        !draft || requestBusy || isRunning()) return;
    if (!enhancerRestore) enhancerRestore = {
      original: ui.generationPrompt.value, epoch: enhancerEpoch, documentId: documentState?.id ?? null
    };
    ui.generationPrompt.value = draft;
    enhancerDraft = null;
    enhancerUi.draft.value = "";
    enhancerMessage = "Suggestion applied. Restore the original at any time.";
    enhancerError = false;
    updateUi();
    ui.generationPrompt.focus();
  }

  function restoreOriginalPrompt() {
    if (!enhancerRestore || enhancerDraft || enhancerPending || requestBusy || isRunning()) return;
    const current = ui.generationPrompt.value;
    ui.generationPrompt.value = enhancerRestore.original;
    enhancerRestore = null;
    // Keep any edits made after applying available for recovery.
    if (current !== ui.generationPrompt.value) {
      enhancerDraft = { key: enhancerKey(), stale: false };
      enhancerUi.draft.value = current;
      enhancerMessage = "Original restored. The previous prompt is available below.";
    } else {
      enhancerMessage = "Original restored.";
    }
    enhancerError = false;
    updateUi();
    ui.generationPrompt.focus();
  }

  function editContextInput(model, maskReady = hasPaintedMask()) {
    const state = documentState;
    const prompt = ui.editPrompt.value.trim();
    if (!model || !state || state.revision === null || state.revision === undefined ||
        !hasImage() || !prompt || !maskReady || samMode || fringePreview ||
        ui.maskOverlay.dataset.drawing === "true") return null;
    const windowValue = editWindowValue(false);
    if (!windowValue) return null;
    const key = JSON.stringify([
      model.id, String(state.id), String(state.revision), prompt, maskVersion,
      ui.useModelPixels.checked, windowValue, editReferencesVersion
    ]);
    return { key, prompt, window: windowValue };
  }

  function contextPreviewKey(operation, model, maskReady) {
    if (!supportsContextPreview(model)) return null;
    if (operation === "generation") {
      const input = generationContextInput(model);
      return input ? JSON.stringify([model.id, input.prompt, input.width, input.height]) : null;
    }
    return editContextInput(model, maskReady)?.key || null;
  }

  function refreshContextPreviewState(model, maskReady) {
    const keys = {
      generation: contextPreviewKey("generation", model, maskReady),
      edit: contextPreviewKey("edit", model, maskReady)
    };
    if (contextPreviewPending && keys[contextPreviewPending.operation] !== contextPreviewPending.key) {
      const pending = contextPreviewPending;
      contextPreviewPending = null;
      contextPreviewSequence += 1;
      pending.controller.abort();
      contextPreviewMessages[pending.operation] = keys[pending.operation] ? "Inputs changed. Check context again." : "";
      contextPreviewMessageKeys[pending.operation] = keys[pending.operation];
    }
    for (const operation of ["generation", "edit"]) {
      const record = contextPreviewRecords[operation];
      if (record && record.key !== keys[operation]) {
        contextPreviewRecords[operation] = null;
        contextPreviewMessages[operation] = keys[operation] ? "Inputs changed. Check context again." : "";
        contextPreviewMessageKeys[operation] = keys[operation];
      }
    }
    for (const operation of ["generation", "edit"]) {
      if (contextPreviewMessageKeys[operation] !== keys[operation]) {
        contextPreviewMessages[operation] = contextPreviewMessages[operation] && keys[operation] ? "Inputs changed. Check context again." : "";
        contextPreviewMessageKeys[operation] = keys[operation];
      }
    }
    return keys;
  }

  function formatContextPreview(payload) {
    const number = (value) => Number(value).toLocaleString("en-US");
    const slots = Array.isArray(payload.image_slots) ? payload.image_slots : [];
    const imageLine = slots.length
      ? `Image slots, in order: ${slots.map((count, index) => `${index === 0 ? "source" : `donor ${index}`} ${number(count)}`).join(" · ")}.`
      : "Reference image slots: none.";
    const denoiser = payload.denoiser || {};
    const memory = payload.memory || {};
    const estimate = Number(memory.estimated_bytes);
    const available = memory.available_host_bytes === null ? null : Number(memory.available_host_bytes);
    const gib = (bytes) => `${(bytes / (1024 ** 3)).toFixed(2)} GiB`;
    const budget = Number.isFinite(estimate)
      ? `${gib(estimate)} estimated; ${Number.isFinite(available) ? `${gib(available)} available host memory` : "available host memory unknown"}`
      : "estimate unavailable; available host memory unknown";
    const sufficiency = memory.sufficient === true ? "looks sufficient at this check" : memory.sufficient === false ? "below the estimate at this check" : "sufficiency unknown";
    return [
      `Text encoder rows: ${number(payload.raw_encoder_rows)} raw → ${number(payload.retained_encoder_rows)} retained; ${number(payload.prompt_and_template_rows)} prompt/template rows.`,
      imageLine,
      `Denoiser rows: ${number(denoiser.prefix_rows)} prefix + ${number(denoiser.target_rows)} target = ${number(denoiser.joint_rows)} joint.`,
      `Text encoder host estimate: ${budget}; ${sufficiency}. Point-in-time snapshot, not a reservation. Metal denoiser memory is checked before denoising.`
    ].join("\n");
  }

  function incompleteContextMessage(operation, model, maskReady) {
    if (!supportsContextPreview(model)) return "";
    if (operation === "generation") return "Add a prompt to check its token and memory estimate.";
    if (!hasImage()) return "Load an image before checking edit context.";
    if (!documentState || documentState.revision === null || documentState.revision === undefined) return "Wait for the image revision to finish before checking edit context.";
    if (!ui.editPrompt.value.trim()) return "Add an edit instruction to check context.";
    if (!maskReady) return "Paint a mask to check its source crop and context.";
    if (samMode || fringePreview) return "Apply or cancel the active selection preview before checking context.";
    if (ui.maskOverlay.dataset.drawing === "true") return "Finish the current brush stroke before checking context.";
    if (windowMode === "custom" && !readWindowBounds(false)) return "Correct the custom edit bounds before checking context.";
    return "Check the prompt, source crop, and reference images before editing.";
  }

  function renderContextPreview(operation, key, model, running, maskReady) {
    const generation = operation === "generation";
    const panel = generation ? ui.generationContextPreview : ui.editContextPreview;
    const button = generation ? ui.generationContextButton : ui.editContextButton;
    const status = generation ? ui.generationContextStatus : ui.editContextStatus;
    const result = generation ? ui.generationContextResult : ui.editContextResult;
    const supported = supportsContextPreview(model);
    panel.hidden = !supported;
    if (!supported) return;
    const pending = contextPreviewPending && contextPreviewPending.operation === operation;
    const record = contextPreviewRecords[operation];
    const freshRecord = record && record.key === key ? record : null;
    result.hidden = !freshRecord;
    result.textContent = freshRecord ? formatContextPreview(freshRecord.payload) : "";
    result.classList.toggle("is-warning", Boolean(freshRecord && freshRecord.payload.memory?.sufficient !== true));
    button.disabled = !key || !statusPayload || requestBusy || running || Boolean(pending);
    button.textContent = pending ? "Checking…" : freshRecord ? "Refresh context check" : "Check Qwen context";
    status.classList.toggle("is-warning", Boolean(!freshRecord && !pending && contextPreviewMessages[operation]));
    status.textContent = pending
      ? "Counting with the pinned tokenizer and checking the current source geometry…"
      : freshRecord ? "" : (contextPreviewMessages[operation] || incompleteContextMessage(operation, model, maskReady));
  }

  async function previewContext(operation) {
    const model = selectedModel();
    const key = contextPreviewKey(operation, model);
    if (!key || !supportsContextPreview(model)) {
      updateUi();
      return;
    }
    if (contextPreviewPending) {
      contextPreviewPending.controller.abort();
      contextPreviewPending = null;
      contextPreviewSequence += 1;
    }
    const controller = new AbortController();
    const sequence = ++contextPreviewSequence;
    contextPreviewPending = { operation, key, sequence, controller };
    contextPreviewMessages[operation] = "";
    contextPreviewMessageKeys[operation] = key;
    updateUi();
    try {
      let body;
      if (operation === "generation") {
        const input = generationContextInput(model);
        if (!input) return;
        body = { model: model.id, operation: "generate", prompt: input.prompt, width: input.width, height: input.height };
      } else {
        const input = editContextInput(model);
        if (!input || !documentState) return;
        const useModelPixels = ui.useModelPixels.checked;
        const mask = await encodeMaskPngBase64(useModelPixels);
        if (sequence !== contextPreviewSequence || contextPreviewKey(operation, selectedModel()) !== key) return;
        body = {
          model: model.id,
          operation: "edit",
          prompt: input.prompt,
          document_id: documentState.id,
          revision: String(documentState.revision),
          mask,
          window: input.window
        };
        if (editReferences.length) body.reference_images = editReferences.map((reference) => reference.base64);
      }
      const payload = await requestJson("/api/context-preview", Object.assign(jsonOptions("POST", body), { signal: controller.signal }));
      if (sequence !== contextPreviewSequence || contextPreviewKey(operation, selectedModel()) !== key) return;
      contextPreviewRecords[operation] = { key, payload };
      contextPreviewMessages[operation] = "";
      contextPreviewMessageKeys[operation] = key;
    } catch (error) {
      if (sequence !== contextPreviewSequence || error?.name === "AbortError") return;
      contextPreviewRecords[operation] = null;
      contextPreviewMessages[operation] = `Context check failed: ${escapeError(error)}`;
      contextPreviewMessageKeys[operation] = key;
    } finally {
      if (contextPreviewPending && contextPreviewPending.sequence === sequence) contextPreviewPending = null;
      if (sequence === contextPreviewSequence) updateUi();
    }
  }

  function updateUi() {
    const state = documentState;
    const running = isRunning();
    const imageAvailable = hasImage();
    const model = selectedModel();
    const canGenerate = Boolean(model && model.available !== false && model.can_generate);
    const previewSupported = supportsResumablePreview(model);
    if (!previewSupported && ui.generationPreview.checked) ui.generationPreview.checked = false;
    const previewMode = ui.generationPreview.checked;
    const canEdit = Boolean(model && model.available !== false && model.can_edit);
    const windowIssue = imageAvailable ? unsupportedWindowMessage(model) : "";
    const promptReady = ui.generationPrompt.value.trim().length > 0;
    const editPromptReady = ui.editPrompt.value.trim().length > 0;
    const maskReady = hasPaintedMask();
    const contextKeys = refreshContextPreviewState(model, maskReady);
    refreshEnhancer();

    ui.emptyStage.hidden = imageAvailable || running;
    ui.imageStage.hidden = !imageAvailable;
    ui.canvasToolbar.hidden = !imageAvailable;
    ui.canvasFooter.hidden = !imageAvailable;
    ui.historyStrip.hidden = !state;
    ui.createSection.hidden = imageAvailable;
    ui.editSection.hidden = !imageAvailable;
    ui.contextSection.hidden = !imageAvailable;
    ui.promptEditSection.hidden = !imageAvailable;
    const referenceSize = canEdit && positiveInteger(model.edit_reference_size);
    ui.referenceSection.hidden = !referenceSize && !editReferences.length;
    ui.addReference.hidden = editReferences.length >= editReferenceLimit(model);
    ui.addReference.disabled = !referenceSize || requestBusy || running;
    for (const [index, card] of Array.from(ui.referenceList.children).entries()) {
      card.querySelector('[data-reference-action="replace"]').disabled =
        requestBusy || running || !referenceSize || index >= editReferenceLimit(model);
      card.querySelector('[data-reference-action="remove"]').disabled = requestBusy || running;
    }
    ui.referenceHint.hidden = !editReferences.length;
    if (editReferences.length) {
      const tag = (number) => model?.id === "qwen-image21" ? `<image${number}>` : `image ${number}`;
      const donors = editReferences.map((_, index) => tag(index + 2)).join(" and ");
      ui.referenceHint.textContent = `Edit the canvas ${tag(1)} using details from ${donors}.`;
    }
    ui.jobOverlay.hidden = !running;
    ui.newImage.disabled = requestBusy || running;
    ui.uploadButton.disabled = requestBusy || running;
    ui.modelSelect.disabled = !models.some((candidate) => candidate.available !== false) || requestBusy || running;
    ui.useModelPixels.disabled = !imageAvailable || requestBusy || running || samMode;
    ui.generationPreview.disabled = !statusPayload || !previewSupported || requestBusy || running;
    const previewChoice = ui.generationPreview.closest(".preview-choice");
    previewChoice.hidden = !previewSupported;
    previewChoice.classList.toggle("is-disabled", ui.generationPreview.disabled);
    ui.generateButton.disabled = !statusPayload || !canGenerate || (previewMode && !previewSupported) || !promptReady || requestBusy || running;
    ui.generateActionLabel.textContent = previewMode ? "Generate 6-step preview" : "Generate image";
    ui.editButton.disabled = !statusPayload || !canEdit || Boolean(windowIssue) || !imageAvailable || !editPromptReady || !maskReady || requestBusy || running || samMode || Boolean(fringePreview) || !state || state.revision === null || state.revision === undefined;
    ui.undo.disabled = !state || !state.can_undo || requestBusy || running;
    ui.redo.disabled = !state || !state.can_redo || requestBusy || running;
    ui.download.disabled = !imageAvailable || !state || !state.image_url;
    ui.resultView.disabled = !imageAvailable || !compareImage || running;
    ui.sourceView.disabled = !imageAvailable || running;
    const preview = currentPreview(state);
    const canResumePreview = Boolean(preview && preview.can_resume === true && !requestBusy && !running);
    ui.previewAction.hidden = !preview || (requestBusy && preview.can_resume === true);
    ui.resumePreviewButton.hidden = !canResumePreview;
    ui.resumePreviewButton.disabled = !canResumePreview;
    if (preview) {
      const completedSteps = positiveInteger(preview.completed_steps) || 6;
      const totalSteps = positiveInteger(preview.total_steps) || 12;
      ui.previewActionTitle.textContent = canResumePreview ? "Resumable preview ready" : (running ? "Preview in use" : "Preview continuation unavailable");
      ui.previewActionDetail.textContent = canResumePreview
        ? `${completedSteps} of ${totalSteps} steps saved. Resume continues with the original model and run settings.`
        : running
          ? `${completedSteps} of ${totalSteps} steps remain in history. Undo can restore this preview after the active job completes.`
          : `Step ${completedSteps} of ${totalSteps} is saved in revision history.`;
    }
    ui.maskOverlay.style.cursor = samMode ? (samPointLabel === 1 ? "crosshair" : "not-allowed") : (tool === "erase" ? "not-allowed" : "crosshair");
    ui.segmentationPreview.hidden = !imageAvailable || !(fringePreview || (currentView === "input" && samMode));
    const canPreviewFringe = imageAvailable && sourceImage?.src === imageUrlFromState(state) &&
      maskReady && !samMode && !requestBusy && !running &&
      ui.maskOverlay.dataset.drawing !== "true" && (windowMode !== "custom" || Boolean(readWindowBounds(false)));
    ui.fringePreview.hidden = Boolean(fringePreview);
    ui.surroundingsPreview.hidden = Boolean(fringePreview);
    ui.surroundingsPreview.disabled = !canPreviewFringe || ui.useModelPixels.checked ||
      !globalThis.StudioMaskRefinement?.proposeSurroundings;
    ui.surroundingsPreview.title = ui.useModelPixels.checked ? "Turn off Use model pixels inside mask to preview graduated coverage." : "";
    ui.fringeApply.textContent = fringePreview?.kind === "surroundings" ? "Apply blend mask" : "Expand mask";
    ui.fringePreview.disabled = !canPreviewFringe || !globalThis.StudioMaskRefinement?.proposeFringe;
    ui.fringeApply.hidden = !fringePreview;
    ui.fringeApply.disabled = !canPreviewFringe || !fringePreview || !isCurrentRefinement(fringePreview.context);
    ui.fringeCancel.hidden = !fringePreview;
    const viewingOldInput = currentView === "input" && compareImage;
    byId("drag-open").disabled = !imageAvailable || !globalThis.StudioDrag || !Number.isSafeInteger(state?.epoch) ||
      !sourceImage || sourceImage.src !== imageUrlFromState(state) || requestBusy || running || samMode ||
      Boolean(fringePreview) || Boolean(viewingOldInput) || ui.maskOverlay.dataset.drawing === "true";
    byId("drag-open").title = viewingOldInput ? "Switch to Result to move the current image." : "Move, rotate or bend the current image";
    ui.samModeButton.hidden = !segmentationAvailable;
    ui.samModeButton.disabled = !imageAvailable || !segmentationContext() || requestBusy || running;
    ui.samModeButton.classList.toggle("is-active", samMode);
    ui.samModeButton.setAttribute("aria-pressed", String(samMode));
    ui.samModeLabel.textContent = samMode ? "SAM 3 active · Exit" : "Select with SAM 3";
    ui.samPanel.hidden = !samMode || !segmentationAvailable;
    ui.samPositive.classList.toggle("is-active", samPointLabel === 1);
    ui.samPositive.setAttribute("aria-pressed", String(samPointLabel === 1));
    ui.samNegative.classList.toggle("is-active", samPointLabel === 0);
    ui.samNegative.setAttribute("aria-pressed", String(samPointLabel === 0));
    const canInteractWithSam = segmentationAvailable && samMode && imageAvailable && currentView === "input";
    const hasIncludePoint = samPoints.some((point) => point.label === 1);
    ui.samPositive.disabled = !canInteractWithSam || requestBusy || running;
    ui.samNegative.disabled = !canInteractWithSam || requestBusy || running;
    ui.samPreview.disabled = !canInteractWithSam || !hasIncludePoint || samPending || requestBusy || running;
    ui.samApply.disabled = !canInteractWithSam || !samPreviewPixels || samPreviewEmpty || samPending || requestBusy || running;
    ui.samReset.disabled = !canInteractWithSam || (!samPoints.length && !samPreviewPixels && !samPreviewEmpty && !samPending) || requestBusy || running;
    ui.samCancel.disabled = !samMode;
    const hasHairMatting = Boolean(globalThis.StudioHairMatting);
    const hasContourRefinement = Boolean(globalThis.StudioMaskRefinement);
    ui.samEdgeControls.hidden = !(hasContourRefinement || hasHairMatting) || !canInteractWithSam || !samPreviewPixels || samPreviewEmpty;
    const canRefine = !ui.samEdgeControls.hidden && !samPending && !requestBusy && !running;
    ui.samHairOption.hidden = !hasHairMatting;
    ui.samHairMatte.disabled = !canRefine || !hasHairMatting;
    ui.samEdgeRefine.disabled = !canRefine || !hasContourRefinement;
    ui.samEdgeRadius.disabled = ui.samEdgeRefine.disabled || !ui.samEdgeRefine.checked;
    ui.samStatus.textContent = samStatusMessage;
    ui.samStatus.classList.toggle("is-error", samStatusError);
    ui.canvasTitle.textContent = imageAvailable ? "Image workbench" : (running ? "Making your image" : "Start with an idea");
    ui.documentNumber.textContent = state && state.id ? `/ ${String(state.id).slice(-8).toUpperCase()}` : "/ NEW";
    if (imageAvailable) {
      const width = Number(state.width) || maskWidth;
      const height = Number(state.height) || maskHeight;
      ui.imageDimensions.textContent = `${width} × ${height} px`;
      ui.revisionLabel.textContent = state.revision === null ? "Draft generation" : `Revision ${state.revision}`;
      ui.revisionChip.textContent = state.revision === null ? "DRAFT" : `REV ${state.revision}`;
    } else if (state) {
      ui.imageDimensions.textContent = "Waiting for image";
      ui.revisionLabel.textContent = "Generation in progress";
      ui.revisionChip.textContent = "DRAFT";
    } else {
      ui.revisionLabel.textContent = "No document yet";
      ui.revisionChip.textContent = "REV —";
    }
    const generationNote = !statusPayload ? "Connect to the local studio to generate." : !model || model.available === false ? "This model is not available." : !canGenerate ? "This model does not support prompt generation." : previewMode && !previewSupported ? "This model cannot create a 6-of-12-step preview." : previewMode ? "Runs steps 1–6 of a 12-step schedule; your regular step setting is kept." : "Images are generated on this machine.";
    ui.generateNote.textContent = generationNote;
    ui.generateNote.classList.toggle("is-warning", !canGenerate || (previewMode && !previewSupported));
    renderContextPreview("generation", contextKeys.generation, model, running, maskReady);
    const editNote = samMode ? "Apply or cancel the SAM 3 selection before generating an edit." : fringePreview ? "Apply or cancel the mask preview before generating an edit." : !statusPayload ? "Connect to the local studio to edit." : !model || model.available === false ? "This model is not available." : !canEdit ? "Masked editing is not enabled for this model. Switch to a model with edit support." : windowIssue ? windowIssue : !maskReady ? "Paint a white area or import a mask to enable editing." : !editPromptReady ? "Add an instruction for the selected area." : "White mask areas are regenerated; black areas are preserved.";
    ui.editNote.textContent = editNote;
    ui.editNote.classList.toggle("is-warning", !canEdit);
    renderContextPreview("edit", contextKeys.edit, model, running, maskReady);
    ui.maskHint.textContent = ui.useModelPixels.checked
      ? "Every selected pixel comes from the model. For hair over clothing, include the entire lock and the area beneath it."
      : "Paint over the area you want the model to regenerate. Intermediate mask values blend with the source.";
    if (model && model.available === false) ui.modelReady.querySelector("span").textContent = "Unavailable";
    updateJobUi();
    updateWindowOverlay();
  }

  function setWindowMode(mode) {
    clearFringePreview();
    windowMode = mode;
    document.querySelectorAll(".context-button").forEach((button) => {
      const active = button.dataset.window === mode;
      button.classList.toggle("is-active", active);
      button.setAttribute("aria-pressed", String(active));
    });
    ui.boundsGrid.hidden = mode !== "custom";
    updateWindowOverlay();
    updateUi();
  }

  function activateTool(nextTool) {
    if (samMode) resetSamState(true);
    tool = nextTool;
    const paint = nextTool === "paint";
    ui.paintTool.classList.toggle("is-active", paint);
    ui.paintTool.setAttribute("aria-pressed", String(paint));
    ui.eraseTool.classList.toggle("is-active", !paint);
    ui.eraseTool.setAttribute("aria-pressed", String(!paint));
    ui.maskOverlay.style.cursor = paint ? "crosshair" : "cell";
    updateUi();
  }

  function setBrushSize(value) {
    brushSize = Math.max(Number(ui.brushSize.min), Math.min(Number(ui.brushSize.max), Math.round(Number(value) || 2)));
    ui.brushSize.value = String(brushSize);
    ui.brushSizeValue.value = `${brushSize} px`;
  }

  function pointerPosition(event) {
    const rect = ui.maskOverlay.getBoundingClientRect();
    if (!rect.width || !rect.height || !maskWidth || !maskHeight) return null;
    // The mask buffer is in source-image pixels; CSS scaling and devicePixelRatio never alter these coordinates.
    return {
      x: Math.max(0, Math.min(maskWidth - 1, Math.floor((event.clientX - rect.left) * maskWidth / rect.width))),
      y: Math.max(0, Math.min(maskHeight - 1, Math.floor((event.clientY - rect.top) * maskHeight / rect.height)))
    };
  }

  function paintCircle(cx, cy, radius, value) {
    if (!maskPixels) return;
    const r = Math.max(1, radius / 2);
    const left = Math.max(0, Math.floor(cx - r));
    const right = Math.min(maskWidth - 1, Math.ceil(cx + r));
    const top = Math.max(0, Math.floor(cy - r));
    const bottom = Math.min(maskHeight - 1, Math.ceil(cy + r));
    const squared = r * r;
    for (let y = top; y <= bottom; y += 1) {
      const dy = y - cy;
      const row = y * maskWidth;
      for (let x = left; x <= right; x += 1) {
        const dx = x - cx;
        if (dx * dx + dy * dy <= squared) maskPixels[row + x] = value;
      }
    }
  }

  function paintLine(from, to, radius, value) {
    const dx = to.x - from.x;
    const dy = to.y - from.y;
    const distance = Math.hypot(dx, dy);
    const interval = Math.max(1, radius / 4);
    const count = Math.max(1, Math.ceil(distance / interval));
    for (let step = 0; step <= count; step += 1) {
      const part = step / count;
      paintCircle(from.x + dx * part, from.y + dy * part, radius, value);
    }
  }

  function beginStroke(event) {
    if (samMode) {
      if (!hasImage() || currentView !== "input" || !maskPixels || event.button !== 0) return;
      const point = pointerPosition(event);
      if (!point) return;
      event.preventDefault();
      addSamPoint(point);
      return;
    }
    if (!hasImage() || currentView !== "input" || !maskPixels || event.button !== 0) return;
    const point = pointerPosition(event);
    if (!point) return;
    event.preventDefault();
    markMaskChanged();
    try { ui.maskOverlay.setPointerCapture(event.pointerId); } catch (_) { /* Pointer capture is optional. */ }
    const value = tool === "paint" ? 255 : 0;
    paintCircle(point.x, point.y, brushSize, value);
    ui.maskOverlay.dataset.lastX = String(point.x);
    ui.maskOverlay.dataset.lastY = String(point.y);
    ui.maskOverlay.dataset.drawing = "true";
    renderMaskOverlay();
    updateMaskLabels();
    updateUi();
  }

  function continueStroke(event) {
    if (ui.maskOverlay.dataset.drawing !== "true") return;
    const point = pointerPosition(event);
    if (!point) return;
    event.preventDefault();
    const previous = { x: Number(ui.maskOverlay.dataset.lastX), y: Number(ui.maskOverlay.dataset.lastY) };
    paintLine(previous, point, brushSize, tool === "paint" ? 255 : 0);
    ui.maskOverlay.dataset.lastX = String(point.x);
    ui.maskOverlay.dataset.lastY = String(point.y);
    renderMaskOverlay();
    updateMaskLabels();
  }

  function endStroke(event) {
    if (ui.maskOverlay.dataset.drawing !== "true") return;
    ui.maskOverlay.dataset.drawing = "false";
    try { if (event && event.pointerId !== undefined) ui.maskOverlay.releasePointerCapture(event.pointerId); } catch (_) { /* Pointer capture is optional. */ }
    updateUi();
  }

  function clearMask() {
    if (!maskPixels || !hasPaintedMask()) return;
    markMaskChanged();
    maskPixels.fill(0);
    maskReferences = null;
    renderMaskOverlay();
    updateMaskLabels();
    updateUi();
    showToast("Edit mask cleared.");
  }

  async function handleImageFile(file) {
    if (byId("drag-dialog").open || requestBusy || isRunning()) return;
    if (!file) return;
    if (!/\.png$/i.test(file.name) && file.type !== "image/png") {
      showToast("Choose a PNG image.", "error");
      return;
    }
    resetSamState(true);
    requestBusy = true;
    updateUi();
    showNote(`Opening ${file.name}…`);
    try {
      const response = await fetch("/api/documents", {
        method: "POST",
        cache: "no-store",
        credentials: "same-origin",
        headers: { "Content-Type": "image/png", Accept: "application/json" },
        body: file
      });
      const raw = await response.text();
      let payload = null;
      if (raw) {
        try { payload = JSON.parse(raw); }
        catch (_) { payload = { error: raw }; }
      }
      if (!response.ok) throw new Error(payload && payload.error ? String(payload.error) : `Upload failed (${response.status})`);
      compareImage = null;
      pendingInputUrl = null;
      maskPixels = null;
      maskWidth = 0;
      maskHeight = 0;
      currentView = "input";
      await applyDocumentState(payload, "upload");
      resetMask(Number(payload.width), Number(payload.height));
      ui.editPrompt.value = "";
      ui.editSeed.value = "1729";
      ui.windowX.value = "0";
      ui.windowY.value = "0";
      ui.windowWidth.value = String(Number(payload.width));
      ui.windowHeight.value = String(Number(payload.height));
      setWindowMode("auto");
      showNote("PNG opened locally. Paint a white region to prepare a masked edit.", "success");
      if (window.innerWidth <= 760) ui.modelSelect.scrollIntoView({ block: "start", behavior: "smooth" });
    } catch (error) {
      showNote(escapeError(error), "error");
    } finally {
      requestBusy = false;
      ui.imageFile.value = "";
      updateUi();
    }
  }

  function editReferenceLimit(model) {
    if (!model?.can_edit || !positiveInteger(model.edit_reference_size)) return 0;
    return positiveInteger(model.max_edit_references) || 1;
  }

  function renderEditReferences() {
    const cards = editReferences.map((reference, index) => {
      const card = ui.referenceTemplate.content.firstElementChild.cloneNode(true);
      card.dataset.index = String(index);
      const label = `Image ${index + 2}`;
      card.querySelector("img").src = reference.url;
      card.querySelector("strong").textContent = label;
      card.querySelector("small").textContent = reference.name;
      card.querySelector('[data-reference-action="replace"]').setAttribute("aria-label", `Replace ${label}`);
      card.querySelector('[data-reference-action="remove"]').setAttribute("aria-label", `Remove ${label}`);
      return card;
    });
    ui.referenceList.replaceChildren(...cards);
  }

  function clearEditReferences() {
    for (const reference of editReferences) URL.revokeObjectURL(reference.url);
    if (editReferences.length) editReferencesVersion += 1;
    editReferences.length = 0;
    renderEditReferences();
  }

  function chooseReferenceFile(index) {
    referenceFileIndex = index;
    ui.referenceFile.click();
  }

  async function handleReferenceFile(file, index) {
    const model = selectedModel();
    const size = positiveInteger(model?.edit_reference_size);
    if (!file || !hasImage() || !size || requestBusy || isRunning() ||
        index > editReferences.length || index >= editReferenceLimit(model)) return;
    const uploadLimit = 20 * 1024 * 1024;
    const supportedFile = /\.(png|jpe?g|webp)$/i.test(file.name) || /^image\/(png|jpeg|webp)$/.test(file.type);
    if (file.size > uploadLimit || !supportedFile) {
      showToast("Choose a PNG, JPEG, or WebP reference up to 20 MiB.", "error");
      return;
    }
    requestBusy = true;
    updateUi();
    let bitmap;
    try {
      bitmap = await createImageBitmap(file);
      const canvas = document.createElement("canvas");
      canvas.width = canvas.height = size;
      const context = canvas.getContext("2d", { alpha: false });
      if (!context) throw new Error("The browser could not prepare the reference image.");
      const scale = size / Math.max(bitmap.width, bitmap.height);
      const width = bitmap.width * scale;
      const height = bitmap.height * scale;
      context.fillStyle = "#808080";
      context.fillRect(0, 0, size, size);
      context.imageSmoothingQuality = "high";
      context.drawImage(bitmap, (size - width) / 2, (size - height) / 2, width, height);
      const png = await new Promise((resolve) => canvas.toBlob(resolve, "image/png"));
      if (!png) throw new Error("The browser could not encode the reference as PNG.");
      const base64 = bytesToBase64(new Uint8Array(await png.arrayBuffer()));
      const url = URL.createObjectURL(png);
      const previous = editReferences[index];
      if (previous) URL.revokeObjectURL(previous.url);
      editReferences[index] = { base64, url, name: file.name };
      editReferencesVersion += 1;
      renderEditReferences();
    } catch (error) {
      showToast(escapeError(error), "error");
    } finally {
      if (bitmap) bitmap.close();
      requestBusy = false;
      updateUi();
    }
  }

  function clampNumber(value, min, max, fallback) {
    const number = Math.round(Number(value));
    return Number.isFinite(number) ? Math.max(min, Math.min(max, number)) : fallback;
  }

  async function generateImage() {
    const model = selectedModel();
    if (!model || !model.can_generate || model.available === false || requestBusy || isRunning()) return;
    const previewMode = ui.generationPreview.checked;
    if (previewMode && !supportsResumablePreview(model)) {
      showNote("This model cannot create a 6-of-12-step preview.", "error");
      return;
    }
    const prompt = ui.generationPrompt.value.trim();
    if (!prompt) {
      ui.generationPrompt.focus();
      return;
    }
    const contextInput = generationContextInput(model);
    const minSteps = positiveInteger(model.steps_min) || 2;
    const maxSteps = positiveInteger(model.steps_max) || 100;
    const width = contextInput.width;
    const height = contextInput.height;
    const steps = previewMode ? 12 : (positiveInteger(model.fixed_steps) || clampNumber(ui.generationSteps.value, minSteps, maxSteps, 36));
    const seed = clampNumber(ui.generationSeed.value, 0, 2147483647, 1729);
    const requestBody = { model: model.id, prompt, width, height, seed, steps };
    if (previewMode) requestBody.preview_at_step = 6;
    resetSamState(true);
    requestBusy = true;
    updateUi();
    showNote(previewMode ? "Submitting a resumable local preview…" : "Submitting a local image job…");
    try {
      const payload = await requestJson("/api/generations", jsonOptions("POST", requestBody));
      documentState = null;
      sourceImage = null;
      compareImage = null;
      maskPixels = null;
      pendingInputUrl = null;
      await applyDocumentState(payload, "generation");
      showNote(previewMode ? "Your 6-step preview was sent to the native model." : "Your prompt was sent to the native model.", "success");
    } catch (error) {
      showNote(escapeError(error), "error");
    } finally {
      requestBusy = false;
      updateUi();
    }
  }

  async function encodeMaskPngBase64(useModelPixels) {
    if (!maskPixels || maskWidth !== Number(documentState.width) || maskHeight !== Number(documentState.height)) throw new Error("The edit mask does not match the source image dimensions.");
    const rowBytes = maskWidth + 1;
    const raw = new Uint8Array(rowBytes * maskHeight);
    for (let y = 0; y < maskHeight; y += 1) {
      const start = y * rowBytes;
      // PNG filter: None. A zero mask sample always stays outside the edit.
      const row = maskPixels.subarray(y * maskWidth, (y + 1) * maskWidth);
      raw.set(useModelPixels ? row.map((coverage) => coverage === 0 ? 0 : 255) : row, start + 1);
    }
    let compressed;
    if (typeof CompressionStream === "function") {
      try {
        const stream = new Blob([raw]).stream().pipeThrough(new CompressionStream("deflate"));
        compressed = new Uint8Array(await new Response(stream).arrayBuffer());
      } catch (_) {
        compressed = deflateStored(raw);
      }
    } else {
      compressed = deflateStored(raw);
    }
    const ihdr = new Uint8Array(13);
    writeU32(ihdr, 0, maskWidth);
    writeU32(ihdr, 4, maskHeight);
    ihdr[8] = 8;
    ihdr[9] = 0; // PNG color type 0: grayscale, not RGB or RGBA.
    ihdr[10] = 0;
    ihdr[11] = 0;
    ihdr[12] = 0;
    const png = joinBytes([
      new Uint8Array([137, 80, 78, 71, 13, 10, 26, 10]),
      pngChunk("IHDR", ihdr),
      pngChunk("IDAT", compressed),
      pngChunk("IEND", new Uint8Array(0))
    ]);
    return bytesToBase64(png);
  }

  function bytesToBase64(bytes) {
    let binary = "";
    const stride = 0x8000;
    for (let offset = 0; offset < bytes.length; offset += stride) binary += String.fromCharCode(...bytes.subarray(offset, offset + stride));
    return btoa(binary);
  }

  function encodeMatteReferences() {
    if (!maskReferences) return undefined;
    const records = [];
    for (let pixel = 0; pixel < maskReferences.length; pixel += 1) {
      const reference = maskReferences[pixel];
      // Brush and eraser overrides take precedence over the applied matte.
      if (reference >= 0 && maskPixels[pixel] > 0 && maskPixels[pixel] < 255 && maskPixels[reference] === 255) records.push(pixel, reference);
    }
    if (!records.length) return undefined;
    const bytes = new Uint8Array(records.length * 4);
    const view = new DataView(bytes.buffer);
    records.forEach((value, index) => view.setUint32(index * 4, value, true));
    return bytesToBase64(bytes);
  }

  function deflateStored(bytes) {
    const pieces = [new Uint8Array([0x78, 0x01])];
    let offset = 0;
    while (offset < bytes.length || (bytes.length === 0 && offset === 0)) {
      const length = Math.min(65535, bytes.length - offset);
      const final = offset + length >= bytes.length;
      const header = new Uint8Array(5);
      header[0] = final ? 1 : 0;
      header[1] = length & 255;
      header[2] = (length >>> 8) & 255;
      const inverse = (~length) & 65535;
      header[3] = inverse & 255;
      header[4] = (inverse >>> 8) & 255;
      pieces.push(header, bytes.subarray(offset, offset + length));
      offset += length;
      if (final) break;
    }
    let a = 1;
    let b = 0;
    for (let index = 0; index < bytes.length; index += 1) {
      a = (a + bytes[index]) % 65521;
      b = (b + a) % 65521;
    }
    const checksum = new Uint8Array(4);
    writeU32(checksum, 0, ((b << 16) | a) >>> 0);
    pieces.push(checksum);
    return joinBytes(pieces);
  }

  const CRC_TABLE = (() => {
    const table = new Uint32Array(256);
    for (let index = 0; index < 256; index += 1) {
      let value = index;
      for (let bit = 0; bit < 8; bit += 1) value = value & 1 ? 0xedb88320 ^ (value >>> 1) : value >>> 1;
      table[index] = value >>> 0;
    }
    return table;
  })();

  function crc32(bytes) {
    let crc = 0xffffffff;
    for (let index = 0; index < bytes.length; index += 1) crc = CRC_TABLE[(crc ^ bytes[index]) & 255] ^ (crc >>> 8);
    return (crc ^ 0xffffffff) >>> 0;
  }

  function pngChunk(name, data) {
    const type = new TextEncoder().encode(name);
    const bytes = joinBytes([type, data]);
    const chunk = new Uint8Array(data.length + 12);
    writeU32(chunk, 0, data.length);
    chunk.set(bytes, 4);
    writeU32(chunk, chunk.length - 4, crc32(bytes));
    return chunk;
  }

  function writeU32(bytes, offset, value) {
    const number = Number(value) >>> 0;
    bytes[offset] = (number >>> 24) & 255;
    bytes[offset + 1] = (number >>> 16) & 255;
    bytes[offset + 2] = (number >>> 8) & 255;
    bytes[offset + 3] = number & 255;
  }

  function joinBytes(parts) {
    const total = parts.reduce((sum, part) => sum + part.length, 0);
    const result = new Uint8Array(total);
    let offset = 0;
    for (const part of parts) { result.set(part, offset); offset += part.length; }
    return result;
  }

  async function runEdit() {
    const model = selectedModel();
    if (!documentState || !hasImage() || !model || !model.can_edit || !hasPaintedMask() || requestBusy || isRunning() || samMode || fringePreview) return;
    if (unsupportedWindowMessage(model)) {
      updateUi();
      return;
    }
    const windowValue = editWindowValue();
    if (!windowValue) return;
    const prompt = ui.editPrompt.value.trim();
    if (!prompt) { ui.editPrompt.focus(); return; }
    requestBusy = true;
    updateUi();
    showNote("Encoding the grayscale edit mask…");
    try {
      const editMaskVersion = maskVersion;
      const useModelPixels = ui.useModelPixels.checked;
      const matte = useModelPixels ? undefined : encodeMatteReferences();
      const mask = await encodeMaskPngBase64(useModelPixels);
      pendingInputUrl = imageUrlFromState(documentState);
      const body = {
        revision: documentState.revision,
        prompt,
        mask,
        matte,
        window: windowValue,
        seed: clampNumber(ui.editSeed.value, 0, 2147483647, 1729),
        steps: clampNumber(ui.editSteps.value, Number(ui.editSteps.min) || 2, Number(ui.editSteps.max) || 100, 40),
        model: model.id
      };
      if (editReferences.length) {
        if (model.max_edit_references) body.reference_images = editReferences.map((reference) => reference.base64);
        else body.reference_image = editReferences[0].base64;
      }
      const payload = await requestJson(`/api/documents/${encodeURIComponent(documentState.id)}/edit`, jsonOptions("POST", body));
      submittedMaskVersion = editMaskVersion;
      await applyDocumentState(payload, "edit-start");
      showNote("Masked edit queued. The input stays available while the result is generated.");
    } catch (error) {
      pendingInputUrl = null;
      showNote(escapeError(error), "error");
    } finally {
      requestBusy = false;
      updateUi();
    }
  }

  async function historyAction(action) {
    if (!documentState || requestBusy || isRunning()) return;
    resetSamState(true);
    requestBusy = true;
    updateUi();
    try {
      const payload = await requestJson(`/api/documents/${encodeURIComponent(documentState.id)}/${action}`, jsonOptions("POST", { revision: documentState.revision }));
      pendingInputUrl = null;
      compareImage = null;
      await applyDocumentState(payload, action);
      showNote(action === "undo" ? "Returned to the previous image revision." : "Restored the next image revision.", "success");
    } catch (error) {
      showNote(escapeError(error), "error");
    } finally {
      requestBusy = false;
      updateUi();
    }
  }

  async function resumePreview() {
    const state = documentState;
    const preview = currentPreview(state);
    if (!state || !preview || preview.can_resume !== true || requestBusy || isRunning()) return;
    const revision = String(state.revision);
    requestBusy = true;
    updateUi();
    showNote("Resuming the saved preview with its original model and run settings…");
    try {
      const payload = await requestJson(`/api/documents/${encodeURIComponent(state.id)}/resume`, jsonOptions("POST", { revision }));
      pendingInputUrl = null;
      compareImage = null;
      await applyDocumentState(payload, "resume");
      showNote("Preview continuation queued. The saved preview remains available through Undo after the result finishes.", "success");
    } catch (error) {
      try {
        const latest = await requestJson(`/api/documents/${encodeURIComponent(state.id)}`, { method: "GET" });
        await applyDocumentState(latest, "resume-reconcile");
      } catch (_) {
        // Keep the original resume error visible if the state refresh also fails.
      }
      showNote(escapeError(error), "error");
    } finally {
      requestBusy = false;
      updateUi();
    }
  }

  async function decodeGrayscalePng(file) {
    if (file.size > MAX_MASK_FILE_BYTES) throw new Error("The grayscale mask PNG is larger than 64 MiB.");
    const bytes = new Uint8Array(await file.arrayBuffer());
    const signature = [137, 80, 78, 71, 13, 10, 26, 10];
    if (bytes.length < 33 || !signature.every((value, index) => bytes[index] === value)) throw new Error("That file is not a PNG image.");
    const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
    let width = 0;
    let height = 0;
    let bitDepth = -1;
    let colorType = -1;
    let interlace = -1;
    const compressedParts = [];
    for (let offset = 8; offset + 12 <= bytes.length;) {
      const length = view.getUint32(offset, false);
      if (length > bytes.length - offset - 12) throw new Error("The PNG file has a truncated chunk.");
      const type = String.fromCharCode(bytes[offset + 4], bytes[offset + 5], bytes[offset + 6], bytes[offset + 7]);
      const dataStart = offset + 8;
      const dataEnd = dataStart + length;
      if (type === "IHDR") {
        if (length !== 13) throw new Error("The PNG header is malformed.");
        width = view.getUint32(dataStart, false);
        height = view.getUint32(dataStart + 4, false);
        bitDepth = bytes[dataStart + 8];
        colorType = bytes[dataStart + 9];
        interlace = bytes[dataStart + 12];
        if (bytes[dataStart + 10] !== 0 || bytes[dataStart + 11] !== 0) throw new Error("Unsupported PNG compression or filter method.");
      } else if (type === "IDAT") {
        compressedParts.push(bytes.subarray(dataStart, dataEnd));
      } else if (type === "IEND") {
        break;
      }
      offset = dataEnd + 4;
    }
    if (colorType !== 0 || bitDepth !== 8 || interlace !== 0) throw new Error("Import an 8-bit grayscale PNG mask (color type 0, non-interlaced).");
    if (!width || !height || width > MAX_MASK_SIDE || height > MAX_MASK_SIDE || width * height > MAX_MASK_PIXELS) throw new Error("The mask dimensions are invalid or exceed 4096 × 4096 pixels.");
    if (!compressedParts.length) throw new Error("The PNG has no image data.");
    if (typeof DecompressionStream !== "function") throw new Error("This browser cannot decode grayscale masks directly. Use a current browser with PNG deflate support.");
    const compressed = joinBytes(compressedParts);
    const expectedInflatedBytes = (width + 1) * height;
    const inflatedParts = [];
    let inflatedLength = 0;
    try {
      const stream = new Blob([compressed]).stream().pipeThrough(new DecompressionStream("deflate"));
      const reader = stream.getReader();
      try {
        while (true) {
          const next = await reader.read();
          if (next.done) break;
          inflatedLength += next.value.byteLength;
          if (inflatedLength > expectedInflatedBytes) {
            await reader.cancel();
            throw new Error("The grayscale PNG expands beyond its declared dimensions.");
          }
          inflatedParts.push(next.value);
        }
      } finally {
        reader.releaseLock();
      }
    } catch (error) {
      if (error && error.message === "The grayscale PNG expands beyond its declared dimensions.") throw error;
      throw new Error("The grayscale PNG data could not be decoded.");
    }
    const stride = width + 1;
    if (inflatedLength !== expectedInflatedBytes) throw new Error("The grayscale PNG dimensions do not match its data.");
    const inflated = joinBytes(inflatedParts);
    const pixels = new Uint8Array(width * height);
    for (let y = 0; y < height; y += 1) {
      const rowStart = y * stride;
      const filter = inflated[rowStart];
      if (filter > 4) throw new Error("The grayscale PNG uses an unsupported row filter.");
      for (let x = 0; x < width; x += 1) {
        const raw = inflated[rowStart + 1 + x];
        const left = x ? pixels[y * width + x - 1] : 0;
        const above = y ? pixels[(y - 1) * width + x] : 0;
        const upperLeft = x && y ? pixels[(y - 1) * width + x - 1] : 0;
        let predictor = 0;
        if (filter === 1) predictor = left;
        else if (filter === 2) predictor = above;
        else if (filter === 3) predictor = Math.floor((left + above) / 2);
        else if (filter === 4) predictor = paeth(left, above, upperLeft);
        pixels[y * width + x] = (raw + predictor) & 255;
      }
    }
    return { width, height, pixels };
  }

  function paeth(left, above, upperLeft) {
    const estimate = left + above - upperLeft;
    const leftDistance = Math.abs(estimate - left);
    const aboveDistance = Math.abs(estimate - above);
    const upperDistance = Math.abs(estimate - upperLeft);
    if (leftDistance <= aboveDistance && leftDistance <= upperDistance) return left;
    return aboveDistance <= upperDistance ? above : upperLeft;
  }

  async function importMaskFile(file) {
    if (!file || !hasImage()) return;
    try {
      const decoded = await decodeGrayscalePng(file);
      if (decoded.width !== maskWidth || decoded.height !== maskHeight) throw new Error(`Mask dimensions must match the source (${maskWidth} × ${maskHeight}).`);
      markMaskChanged();
      maskPixels = decoded.pixels;
      maskReferences = null;
      renderMaskOverlay();
      updateMaskLabels();
      updateUi();
      showNote(`Imported grayscale mask with exact ${decoded.width} × ${decoded.height} coverage values.`, "success");
    } catch (error) {
      showNote(escapeError(error), "error");
    } finally {
      ui.maskFile.value = "";
    }
  }

  function downloadImage() {
    if (!documentState || !documentState.image_url) return;
    const url = imageUrlFromState(documentState);
    if (!url) return;
    const anchor = document.createElement("a");
    anchor.href = url;
    anchor.download = `cogni-image-${documentState.id}-rev-${documentState.revision == null ? "draft" : documentState.revision}.png`;
    anchor.rel = "noopener";
    document.body.append(anchor);
    anchor.click();
    anchor.remove();
  }

  function startNewImage() {
    enhancerEpoch += 1;
    enhancerDraft = null;
    enhancerRestore = null;
    enhancerMessage = "";
    enhancerError = false;
    enhancerUi.draft.value = "";
    if (pollTimer) window.clearTimeout(pollTimer);
    pollTimer = null;
    safeStorage.remove(DOCUMENT_KEY);
    clearDocumentUrl();
    clearFringePreview();
    resetSamState(true);
    clearEditReferences();
    documentState = null;
    sourceImage = null;
    compareImage = null;
    maskPixels = null;
    maskReferences = null;
    maskWidth = 0;
    maskHeight = 0;
    pendingInputUrl = null;
    currentView = "input";
    ui.generationPrompt.value = "";
    ui.editPrompt.value = "";
    showNote("");
    updateUi();
    ui.generationPrompt.focus({ preventScroll: true });
  }

  function isTextEntry(target) {
    if (!target) return false;
    const tag = target.tagName;
    return tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT" || target.isContentEditable;
  }

  function onKeyDown(event) {
    if (byId("drag-dialog").open) return;
    const typing = isTextEntry(event.target);
    if ((event.metaKey || event.ctrlKey) && !event.altKey && !typing && event.key.toLowerCase() === "z") {
      event.preventDefault();
      void historyAction(event.shiftKey ? "redo" : "undo");
      return;
    }
    if ((event.metaKey || event.ctrlKey) && event.key === "Enter" && !event.altKey) {
      event.preventDefault();
      if (hasImage()) void runEdit();
      else void generateImage();
      return;
    }
    if (typing || event.metaKey || event.ctrlKey || event.altKey) return;
    if (event.key.toLowerCase() === "b" && hasImage()) { activateTool("paint"); return; }
    if (event.key.toLowerCase() === "e" && hasImage()) { activateTool("erase"); return; }
    if (event.key === "+" || event.key === "=" || event.code === "NumpadAdd") {
      if (hasImage()) { event.preventDefault(); setBrushSize(brushSize + 10); }
    } else if (event.key === "-" || event.key === "_" || event.code === "NumpadSubtract") {
      if (hasImage()) { event.preventDefault(); setBrushSize(brushSize - 10); }
    }
  }

  function bindEvents() {
    byId("drag-open").addEventListener("click", openDrag);
    ui.newImage.addEventListener("click", startNewImage);
    byId("empty-create-button").addEventListener("click", () => ui.generationPrompt.focus());
    byId("empty-upload-button").addEventListener("click", () => ui.imageFile.click());
    ui.uploadButton.addEventListener("click", () => ui.imageFile.click());
    ui.imageFile.addEventListener("change", () => void handleImageFile(ui.imageFile.files && ui.imageFile.files[0]));
    ui.maskFile.addEventListener("change", () => void importMaskFile(ui.maskFile.files && ui.maskFile.files[0]));
    ui.importMask.addEventListener("click", () => ui.maskFile.click());
    ui.fringePreview.addEventListener("click", previewFringe);
    ui.surroundingsPreview.addEventListener("click", () => previewRefinement("surroundings"));
    ui.fringeApply.addEventListener("click", applyFringePreview);
    ui.fringeCancel.addEventListener("click", () => {
      const kind = fringePreview?.kind;
      clearFringePreview();
      updateUi();
      (kind === "surroundings" ? ui.surroundingsPreview : ui.fringePreview).focus({ preventScroll: true });
    });
    ui.generateButton.addEventListener("click", () => void generateImage());
    ui.generationContextButton.addEventListener("click", () => void previewContext("generation"));
    ui.generationPreview.addEventListener("change", updateUi);
    ui.resumePreviewButton.addEventListener("click", () => void resumePreview());
    ui.editButton.addEventListener("click", () => void runEdit());
    ui.editContextButton.addEventListener("click", () => void previewContext("edit"));
    ui.addReference.addEventListener("click", () => chooseReferenceFile(editReferences.length));
    ui.referenceFile.addEventListener("change", () => {
      const file = ui.referenceFile.files[0];
      ui.referenceFile.value = "";
      void handleReferenceFile(file, referenceFileIndex);
    });
    ui.referenceList.addEventListener("click", (event) => {
      const button = event.target.closest("button[data-reference-action]");
      if (!button || button.disabled) return;
      const index = Number(button.closest(".reference-card").dataset.index);
      if (button.dataset.referenceAction === "replace") {
        chooseReferenceFile(index);
        return;
      }
      const [removed] = editReferences.splice(index, 1);
      URL.revokeObjectURL(removed.url);
      editReferencesVersion += 1;
      renderEditReferences();
      updateUi();
      if (!ui.addReference.hidden && !ui.addReference.disabled) ui.addReference.focus();
    });
    ui.undo.addEventListener("click", () => void historyAction("undo"));
    ui.redo.addEventListener("click", () => void historyAction("redo"));
    ui.download.addEventListener("click", downloadImage);
    byId("random-seed-button").addEventListener("click", () => { ui.generationSeed.value = String(Math.floor(Math.random() * 2147483647)); });
    ui.generationSteps.addEventListener("input", () => { ui.generationStepsValue.value = ui.generationSteps.value; });
    ui.generationPrompt.addEventListener("input", updateUi);
    enhancerUi.button.addEventListener("click", () => void enhancePrompt());
    enhancerUi.use.addEventListener("click", useEnhancedPrompt);
    enhancerUi.restore.addEventListener("click", restoreOriginalPrompt);
    enhancerUi.draft.addEventListener("input", updateUi);
    enhancerUi.discard.addEventListener("click", () => {
      enhancerDraft = null;
      enhancerUi.draft.value = "";
      enhancerMessage = "Suggestion discarded.";
      enhancerError = false;
      updateUi();
    });
    [ui.generationWidth, ui.generationHeight, ui.generationSize].forEach((input) => input.addEventListener("input", updateUi));
    ui.editPrompt.addEventListener("input", updateUi);
    ui.modelSelect.addEventListener("change", () => {
      const previousModel = selectedModel();
      if (previousModel && !positiveInteger(previousModel.fixed_steps)) {
        rememberedFlexibleEditSteps = clampNumber(ui.editSteps.value, positiveInteger(previousModel.steps_min) || 2, positiveInteger(previousModel.steps_max) || 100, 40);
      }
      selectedModelId = ui.modelSelect.value;
      safeStorage.set(MODEL_KEY, selectedModelId);
      updateModelDetails();
      updateUi();
    });
    ui.paintTool.addEventListener("click", () => activateTool("paint"));
    ui.eraseTool.addEventListener("click", () => activateTool("erase"));
    ui.samModeButton.addEventListener("click", toggleSamMode);
    ui.samPositive.addEventListener("click", () => setSamPointLabel(1));
    ui.samNegative.addEventListener("click", () => setSamPointLabel(0));
    ui.samPreview.addEventListener("click", () => void previewSamSelection());
    ui.samEdgeRefine.addEventListener("change", refineSamPreview);
    ui.samHairMatte.addEventListener("change", refineSamPreview);
    ui.samEdgeRadius.addEventListener("input", () => { ui.samEdgeWidth.value = `${ui.samEdgeRadius.value} px`; });
    ui.samEdgeRadius.addEventListener("change", refineSamPreview);
    ui.samApply.addEventListener("click", applySamSelection);
    ui.samReset.addEventListener("click", resetSamPoints);
    ui.samCancel.addEventListener("click", () => { resetSamState(true); updateUi(); });
    ui.clearMask.addEventListener("click", clearMask);
    ui.useModelPixels.addEventListener("change", () => { clearFringePreview(); renderMaskOverlay(); updateUi(); });
    ui.brushSize.addEventListener("input", () => setBrushSize(ui.brushSize.value));
    ui.maskOverlay.addEventListener("pointerdown", beginStroke);
    ui.maskOverlay.addEventListener("pointermove", continueStroke);
    ui.maskOverlay.addEventListener("pointerup", endStroke);
    ui.maskOverlay.addEventListener("pointercancel", endStroke);
    ui.maskOverlay.addEventListener("lostpointercapture", endStroke);
    document.querySelectorAll(".context-button").forEach((button) => button.addEventListener("click", () => setWindowMode(button.dataset.window)));
    [ui.windowX, ui.windowY, ui.windowWidth, ui.windowHeight].forEach((input) => input.addEventListener("input", () => { clearFringePreview(); readWindowBounds(false); updateWindowOverlay(); updateUi(); }));
    ui.sourceView.addEventListener("click", () => setCurrentView("input"));
    ui.resultView.addEventListener("click", () => setCurrentView("result"));
    byId("fit-button").addEventListener("click", () => { renderCanvasImage(currentInputImage()); ui.canvasViewport.scrollIntoView({ block: "nearest", behavior: "smooth" }); });
    document.addEventListener("keydown", onKeyDown);
    window.addEventListener("resize", renderSamOverlay);

    let dragDepth = 0;
    ui.canvasViewport.addEventListener("dragenter", (event) => {
      event.preventDefault();
      dragDepth += 1;
      ui.dropOverlay.hidden = false;
    });
    ui.canvasViewport.addEventListener("dragover", (event) => event.preventDefault());
    ui.canvasViewport.addEventListener("dragleave", (event) => {
      event.preventDefault();
      dragDepth = Math.max(0, dragDepth - 1);
      if (dragDepth === 0) ui.dropOverlay.hidden = true;
    });
    ui.canvasViewport.addEventListener("drop", (event) => {
      event.preventDefault();
      dragDepth = 0;
      ui.dropOverlay.hidden = true;
      const file = event.dataTransfer && event.dataTransfer.files && event.dataTransfer.files[0];
      if (file) void handleImageFile(file);
    });
    window.addEventListener("dragover", (event) => event.preventDefault());
    window.addEventListener("drop", (event) => event.preventDefault());
  }

  async function initialize() {
    bindEvents();
    setBrushSize(brushSize);
    setWindowMode("auto");
    activateTool("paint");
    await loadStatus();
    await loadSegmentationCapability();
    await loadStoredDocument();
    updateUi();
  }

  void initialize();
})();
