(function () {
  "use strict";
  const defaults = Object.freeze({x: 52, y: 88, z: 78, azimuth: 12, elevation: 45});
  const bounds = {x: [18, 174], y: [18, 174], z: [40, 105], azimuth: [-180, 180], elevation: [30, 80]};
  const keys = Object.keys(defaults);
  const clamp = (key, value) => Math.max(bounds[key][0], Math.min(bounds[key][1], Math.round(value)));
  const equal = (a, b) => keys.every(key => a[key] === b[key]);

  // Persist only five bounded integers, in the tab URL. No source document
  // or revision is modified. A different scene schema gets its own version.
  function poseHash(scene) {
    return "#v1/" + keys.map(k => scene[k]).join("/");
  }
  function readPose(hash) {
    if (!/^#v1\/(-?\d{1,3}\/){4}-?\d{1,3}$/.test(hash)) return {...defaults};
    const values = hash.split("/").slice(1).map(Number);
    if (!keys.every((k, i) => clamp(k, values[i]) === values[i])) return {...defaults};
    return Object.fromEntries(keys.map((k, i) => [k, values[i]]));
  }

  // One request at a time. Changes made while it runs replace the pending scene.
  function createPreviewQueue({request, paint, progress, fail, schedule}) {
    let revision = 0, active = false, scheduled = false, latest, gesture;
    function enqueue() {
      if (active || scheduled) return;
      scheduled = true;
      schedule(run);
    }
    async function run() {
      scheduled = false;
      if (active || !latest) return;
      active = true;
      const current = revision, snapshot = latest, owner = gesture;
      try {
        const result = await request(snapshot);
        if (current === revision) paint(result, snapshot);
        // Keep a continuous gesture moving even when input outruns the server.
        // Intermediate frames never enable exports or cross gesture boundaries.
        else if (owner && owner === gesture && progress) progress(result, owner);
      } catch (error) {
        if (current === revision) fail(error);
      } finally {
        active = false;
        if (current !== revision) enqueue();
      }
    }
    return {update(scene, owner = null) {
      latest = {...scene};
      gesture = owner;
      revision++;
      enqueue();
    }};
  }
  if (typeof module !== "undefined" && module.exports) {
    module.exports = {defaults, bounds, clamp, equal, createPreviewQueue, poseHash, readPose};
  }
  if (typeof document === "undefined") return;

  const el = id => document.getElementById(id);
  const canvas = el("scene-canvas"), ctx = canvas.getContext("2d");
  const undo = el("undo"), redo = el("redo"), reset = el("reset");
  const history = [], future = [];
  let scene = readPose(location.hash), drag = null, rangeStart = null, available = new Set(), exporting = false;
  const exportButtons = {qwen: el("export-qwen"), ideogram: el("export-ideogram")};
  function updateExport() {
    for (const codec of Object.keys(exportButtons)) {
      exportButtons[codec].disabled = exporting || !available.has(codec);
    }
  }
  function sync() {
    for (const key of keys) {
      el(key).value = scene[key];
      el(key + "-value").value = scene[key] + (key === "azimuth" || key === "elevation" ? "°" : "");
    }
    undo.disabled = !history.length;
    redo.disabled = !future.length;
    reset.disabled = equal(scene, defaults);
  }
  function changed() {
    available.clear();
    updateExport();
    el("latency").textContent = "Updating…";
    el("export-status").textContent = "Waiting for current preview.";
    sync();
    queue.update(scene, drag || rangeStart);
  }
  // Chromium can delay the next local fetch while processing a navigation.
  // Persist only the last committed edit, outside the continuous render loop.
  let saveTimer, pendingHash;
  function flushPose() {
    clearTimeout(saveTimer);
    if (!pendingHash || pendingHash === location.hash) return;
    window.history.replaceState(null, "", pendingHash);
    pendingHash = null;
  }
  function savePose() {
    pendingHash = poseHash(scene);
    clearTimeout(saveTimer);
    saveTimer = setTimeout(flushPose, 160);
  }
  window.addEventListener("pagehide", flushPose);
  function commit(before) {
    if (!equal(before, scene)) {
      history.push({...before});
      if (history.length > 100) history.shift();
      future.length = 0;
      savePose();
    }
    sync();
  }
  function apply(next) {
    const before = {...scene};
    scene = {...next};
    if (!equal(before, scene)) { commit(before); changed(); }
  }
  const queue = createPreviewQueue({
    schedule: callback => queueMicrotask(callback),
    async request(snapshot) {
      const response = await fetch("/api/scene-lab/preview", {
        method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify(snapshot)
      });
      if (!response.ok) throw new Error("Preview unavailable (" + response.status + ")");
      const pixels = new Uint8ClampedArray(await response.arrayBuffer());
      if (pixels.length !== 512 * 512 * 4) throw new Error("Unexpected preview size");
      return {
        pixels, ms: response.headers.get("X-Scene-Ms"),
        codecs: (response.headers.get("X-Scene-Codecs") || "").split(",").map(s => s.trim().toLowerCase())
      };
    },
    progress(result, owner) {
      if (owner === drag || owner === rangeStart) {
        ctx.putImageData(new ImageData(result.pixels, 512, 512), 0, 0);
      }
    },
    paint(result) {
      ctx.putImageData(new ImageData(result.pixels, 512, 512), 0, 0);
      available = new Set(result.codecs);
      updateExport();
      el("latency").textContent = result.ms && Number.isFinite(Number(result.ms))
        ? "Rendered in " + Math.round(Number(result.ms)) + " ms" : "Preview updated";
      el("export-status").textContent = available.has("qwen") || available.has("ideogram")
        ? "Available exports use an experimental projection." : "No local VAE projections available.";
    },
    fail(error) {
      el("latency").textContent = error.message || "Preview failed";
      el("export-status").textContent = "Export unavailable until preview succeeds.";
    }
  });

  for (const key of keys) {
    const input = el(key);
    input.addEventListener("input", () => {
      if (!rangeStart) rangeStart = {...scene};
      const value = clamp(key, Number(input.value));
      if (scene[key] !== value) { scene = {...scene, [key]: value}; changed(); }
    });
    const finish = () => { if (rangeStart) { commit(rangeStart); rangeStart = null; } };
    input.addEventListener("change", finish);
    input.addEventListener("blur", finish);
  }
  function finishRange() {
    if (rangeStart) { commit(rangeStart); rangeStart = null; }
  }
  function moveHistory(from, to) {
    finishRange();
    if (drag || !from.length) return;
    to.push({...scene});
    scene = from.pop();
    savePose();
    changed();
  }
  undo.addEventListener("click", () => moveHistory(history, future));
  redo.addEventListener("click", () => moveHistory(future, history));
  reset.addEventListener("click", () => { finishRange(); apply(defaults); });
  const presets = {
    edge: {x: 151, y: 90, z: 80, azimuth: 180, elevation: 45},
    across: {x: 40, y: 94, z: 102, azimuth: 0, elevation: 45},
    table: {x: 45, y: 144, z: 65, azimuth: -75, elevation: 52}
  };
  document.querySelectorAll("[data-preset]").forEach(button => {
    button.addEventListener("click", () => { finishRange(); apply(presets[button.dataset.preset]); });
  });
  function point(event) {
    const rect = canvas.getBoundingClientRect();
    return {x: (event.clientX - rect.left) * 192 / rect.width,
      y: (event.clientY - rect.top) * 192 / rect.height};
  }
  canvas.addEventListener("pointerdown", event => {
    if (drag || event.button !== 0) return;
    const p = point(event);
    if (Math.hypot(p.x - scene.x, p.y - scene.y) > 20) return;
    finishRange();
    drag = {id: event.pointerId, before: {...scene}, dx: p.x - scene.x, dy: p.y - scene.y};
    canvas.setPointerCapture(event.pointerId);
    canvas.classList.add("dragging");
    event.preventDefault();
  });
  canvas.addEventListener("pointermove", event => {
    if (!drag || event.pointerId !== drag.id) return;
    const p = point(event);
    const next = {...scene, x: clamp("x", p.x - drag.dx), y: clamp("y", p.y - drag.dy)};
    if (!equal(next, scene)) { scene = next; changed(); }
  });
  function endDrag(event, cancel) {
    if (!drag || event.pointerId !== drag.id) return;
    const before = drag.before;
    drag = null;
    canvas.classList.remove("dragging");
    if (cancel) {
      if (!equal(before, scene)) { scene = before; changed(); }
    } else commit(before);
  }
  canvas.addEventListener("pointerup", event => endDrag(event, false));
  canvas.addEventListener("pointercancel", event => endDrag(event, true));
  canvas.addEventListener("lostpointercapture", event => endDrag(event, true));
  canvas.addEventListener("keydown", event => {
    const delta = {ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, -1], ArrowDown: [0, 1]}[event.key];
    if (!delta || drag) return;
    event.preventDefault();
    const step = event.shiftKey ? 5 : 1;
    apply({...scene, x: clamp("x", scene.x + delta[0] * step), y: clamp("y", scene.y + delta[1] * step)});
  });
  document.addEventListener("keydown", event => {
    if (!(event.ctrlKey || event.metaKey) || event.altKey || event.key.toLowerCase() !== "z") return;
    if (drag) return;
    event.preventDefault();
    if (event.shiftKey) moveHistory(future, history);
    else moveHistory(history, future);
  });
  for (const [codec, button] of Object.entries(exportButtons)) {
    button.addEventListener("click", async () => {
      if (exporting || !available.has(codec)) return;
      const snapshot = {...scene};
      exporting = true;
      updateExport();
      el("export-status").textContent = "Preparing " + codec + " export…";
      try {
        const response = await fetch("/api/scene-lab/latent/" + codec, {
          method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify(snapshot)
        });
        if (!response.ok) throw new Error("Export failed (" + response.status + ")");
        const data = await response.blob();
        if (data.size !== (codec === "qwen" ? 36864 : 73728)) throw new Error("Unexpected latent size");
        const url = URL.createObjectURL(data);
        const link = document.createElement("a");
        link.href = url;
        link.download = "scene-" + codec + "-" + keys.map(k => snapshot[k]).join("_") + ".f32";
        document.body.appendChild(link);
        link.click();
        link.remove();
        setTimeout(() => URL.revokeObjectURL(url), 1000);
        el("export-status").textContent = "Experimental " + codec + " export downloaded.";
      } catch (error) {
        el("export-status").textContent = error.message || "Export failed.";
      } finally { exporting = false; updateExport(); }
    });
  }
  sync();
  changed();
})();
