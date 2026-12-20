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

  const ids = ["jade", "amber", "violet"];
  const radii = {jade: [22, 14, 10], amber: [20, 12, 9], violet: [17, 15, 8]};
  const multiDefaults = {
    objects: [
      {id: "jade", x: 52, y: 88, z: 78, angle: 0},
      {id: "amber", x: 119, y: 96, z: 48, angle: 30},
      {id: "violet", x: 101, y: 48, z: 70, angle: -35}
    ],
    azimuth: 12,
    elevation: 45
  };
  const clone = (value) => structuredClone(value);
  const same = (a, b) => JSON.stringify(a) === JSON.stringify(b);
  const multiBounds = {
    x: [24, 168],
    y: [24, 168],
    z: [40, 105],
    angle: [-180, 180],
    azimuth: [-180, 180],
    elevation: [30, 80]
  };
  const bounded = (key, n) => Math.max(multiBounds[key][0], Math.min(multiBounds[key][1], Math.round(n)));
  function multiHash(scene) {
    return (
      "#v2/" + [...scene.objects.flatMap((o) => [o.x, o.y, o.z, o.angle]), scene.azimuth, scene.elevation].join("/")
    );
  }
  function readMulti(hash) {
    if (!/^#v2\/(?:-?\d{1,3}\/){13}-?\d{1,3}$/.test(hash)) return null;
    const v = hash.split("/").slice(1).map(Number);
    const objects = ids.map((id, i) => ({id, x: v[i * 4], y: v[i * 4 + 1], z: v[i * 4 + 2], angle: v[i * 4 + 3]}));
    if (
      !objects.every((o) => ["x", "y", "z", "angle"].every((k) => bounded(k, o[k]) === o[k])) ||
      bounded("azimuth", v[12]) !== v[12] ||
      bounded("elevation", v[13]) !== v[13]
    )
      return null;
    return {objects, azimuth: v[12], elevation: v[13]};
  }
  function hitObject(scene, x, y) {
    if (!scene.objects) return Math.hypot(x - scene.x, y - scene.y) <= 20 ? "jade" : null;
    let winner = null,
      depth = -Infinity;
    for (const o of scene.objects) {
      const [rx, ry, rz] = radii[o.id],
        a = (o.angle * Math.PI) / 180;
      const dx = x - o.x,
        dy = y - o.y,
        u = dx * Math.cos(a) + dy * Math.sin(a),
        v = dy * Math.cos(a) - dx * Math.sin(a);
      const q = 1 - (u / rx) ** 2 - (v / ry) ** 2;
      if (q < 0) continue;
      const z = o.z + rz * Math.sqrt(q);
      if (z > depth) {
        depth = z;
        winner = o.id;
      }
    }
    return winner;
  }

  // Every selection or edit invalidates outstanding decode results, including
  // image decoding that finishes after the network request.
  function createDecodeGuard() {
    let generation = 0;
    return {
      invalidate() { generation++; },
      start() { return ++generation; },
      current(ticket) { return ticket === generation; }
    };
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
      latest = clone(scene);
      gesture = owner;
      revision++;
      enqueue();
    }};
  }
  if (typeof module !== "undefined" && module.exports) {
    module.exports = {defaults, bounds, clamp, equal, createPreviewQueue, createDecodeGuard, poseHash, readPose, multiDefaults, multiHash, readMulti, hitObject, bounded};
  }
  if (typeof document === "undefined") return;

  const el = id => document.getElementById(id);
  const canvas = el("scene-canvas"), ctx = canvas.getContext("2d");
  const undo = el("undo"), redo = el("redo"), reset = el("reset");
  const history = [], future = [];
  const initialMulti = readMulti(location.hash);
  let scene = initialMulti || (location.hash.startsWith("#v1/") ? readPose(location.hash) : clone(multiDefaults));
  let active = "jade", drag = null, rangeStart = null, available = new Set(), exporting = false;
  let decoders = new Set(), geometryFrame = null, nativeVisible = false, decoding = false;
  const decodeGuard = createDecodeGuard();
  // At most one 192-square bitmap per codec, valid only until the next edit.
  const decoded = new Map();
  const previewMode = el("preview-mode"), inspect = el("inspect-latent");
  const codecNames = {qwen: "Qwen", ideogram: "Ideogram"};
  const exportButtons = {qwen: el("export-qwen"), ideogram: el("export-ideogram")};
  function updateInspection() {
    for (const option of previewMode.options) {
      if (option.value !== "geometry") option.disabled = !decoders.has(option.value);
    }
    inspect.textContent = decoding ? "Decoding…" : "Decode preview";
    inspect.disabled = decoding || !decoders.has(previewMode.value) || decoded.has(previewMode.value);
  }
  function stageGeometry() {
    if (nativeVisible && geometryFrame) ctx.putImageData(geometryFrame, 0, 0);
    nativeVisible = false;
    marker();
    el("latency").hidden = false;
    el("stage-mode").textContent = "Procedural preview";
    el("stage-resolution").textContent = "512 × 512";
    canvas.setAttribute("aria-label", "Scene preview. Select and drag an object, or use arrow keys when focused.");
  }
  function showDecode(codec, bitmap, detail) {
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    ctx.drawImage(bitmap, 0, 0, canvas.width, canvas.height);
    nativeVisible = true;
    el("selection-marker").hidden = true;
    el("latency").hidden = true;
    el("stage-mode").textContent = codecNames[codec] + " latent decode";
    el("stage-resolution").textContent = "192 × 192 native";
    canvas.setAttribute("aria-label", codecNames[codec] + " decoded latent preview, 192 by 192 pixels.");
    el("native-status").textContent = codecNames[codec] + " · 192 × 192 · " + detail;
  }
  function resetInspection() {
    decodeGuard.invalidate();
    decoding = false;
    previewMode.value = "geometry";
    stageGeometry();
    updateInspection();
  }
  function decoderStatus() {
    el("native-status").textContent = decoders.size
      ? "Select a decoder to inspect its 192 × 192 output. Editing returns to geometry."
      : "No local latent decoders available.";
  }
  previewMode.addEventListener("change", () => {
    decodeGuard.invalidate();
    decoding = false;
    stageGeometry();
    updateInspection();
    if (previewMode.value === "geometry") decoderStatus();
    else if (decoded.has(previewMode.value)) showDecode(previewMode.value, decoded.get(previewMode.value), "Cached for this pose");
    else el("native-status").textContent = codecNames[previewMode.value] + " selected. Decode to inspect this pose.";
  });
  inspect.addEventListener("click", async () => {
    const codec = previewMode.value;
    if (decoding || !decoders.has(codec) || decoded.has(codec)) return;
    const ticket = decodeGuard.start();
    const snapshot = clone(scene);
    decoding = true;
    updateInspection();
    el("native-status").textContent = "Decoding " + codecNames[codec] + "…";
    let bitmap;
    try {
      const response = await fetch("/api/scene-lab/decode/" + codec, {
        method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify(snapshot)
      });
      if (!response.ok) {
        await response.text();
        throw new Error(response.status === 409 ? "Another preview is decoding. Retry shortly." : "Decode failed (" + response.status + ")");
      }
      bitmap = await createImageBitmap(await response.blob());
      if (bitmap.width !== 192 || bitmap.height !== 192) throw new Error("Unexpected decoded image size");
      if (!decodeGuard.current(ticket)) return;
      const ms = response.headers.get("X-Scene-Ms");
      showDecode(codec, bitmap, ms && Number.isFinite(Number(ms)) ? Math.round(Number(ms)) + " ms" : "Decoded");
      decoded.set(codec, bitmap);
      bitmap = null;
    } catch (error) {
      if (decodeGuard.current(ticket)) {
        stageGeometry();
        el("native-status").textContent = error.message || "Decode failed.";
      }
    } finally {
      if (bitmap) bitmap.close();
      if (decodeGuard.current(ticket)) { decoding = false; updateInspection(); }
    }
  });
  function updateExport() {
    for (const codec of Object.keys(exportButtons)) {
      exportButtons[codec].disabled = exporting || !available.has(codec);
    }
  }
  const selected = () => scene.objects ? scene.objects.find(o => o.id === active) : scene;
  const snapshotState = () => ({scene:clone(scene),active});
  function marker() {
    const o = selected(), m = el("selection-marker");
    m.style.left = (o.x / 192 * 100) + "%";
    m.style.top = (o.y / 192 * 100) + "%";
    const [rx, ry] = scene.objects ? radii[active] : [18, 18];
    m.style.width = (rx * 2 / 192 * 100) + "%";
    m.style.height = (ry * 2 / 192 * 100) + "%";
    m.style.transform = "translate(-50%, -50%) rotate(" + (o.angle || 0) + "deg)";
    m.hidden = nativeVisible;
  }
  function sync() {
    for (const key of ["x","y"]) {
      el(key).min = scene.objects ? 24 : 18;
      el(key).max = scene.objects ? 168 : 174;
    }
    const o = selected();
    for (const key of ["x","y","z","angle","azimuth","elevation"]) {
      const value = key === "azimuth" || key === "elevation" ? scene[key] : o[key] || 0;
      el(key).value = value;
      el(key + "-value").value = value + (["angle","azimuth","elevation"].includes(key) ? "°" : "");
    }
    el("angle").disabled = !scene.objects;
    el("scene-version").value = scene.objects ? "v2" : "v1";
    document.querySelectorAll("button[data-object]").forEach(b => {
      b.disabled = !scene.objects && b.dataset.object !== "jade";
      b.setAttribute("aria-pressed", String(b.dataset.object === active));
    });
    marker();
    undo.disabled = !history.length;
    redo.disabled = !future.length;
    reset.disabled = same(scene, scene.objects ? multiDefaults : defaults);
  }
  function changed() {
    for (const bitmap of decoded.values()) bitmap.close();
    decoded.clear();
    resetInspection();
    decoders.clear();
    updateInspection();
    el("native-status").textContent = "Waiting for decoder availability.";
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
    pendingHash = scene.objects ? multiHash(scene) : poseHash(scene);
    clearTimeout(saveTimer);
    saveTimer = setTimeout(flushPose, 160);
  }
  window.addEventListener("pagehide", flushPose);
  function commit(before) {
    if (!same(before.scene,scene)) {
      history.push(before);
      if (history.length > 100) history.shift();
      future.length = 0;
      savePose();
    }
    sync();
  }
  function apply(next, nextActive = active) {
    const before = snapshotState();
    if (same(scene,next)) { active = nextActive; sync(); return; }
    scene = clone(next); active = nextActive;
    commit(before); changed();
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
        memory: response.headers.get("X-Scene-Memory") === "1",
        pixels, ms: response.headers.get("X-Scene-Ms"),
        codecs: (response.headers.get("X-Scene-Codecs") || "").split(",").map(s => s.trim().toLowerCase()),
        decoders: (response.headers.get("X-Scene-Decoders") || "").split(",").map(s => s.trim().toLowerCase()).filter(s => s in codecNames)
      };
    },
    progress(result, owner) {
      if (owner === drag || owner === rangeStart) {
        geometryFrame = new ImageData(result.pixels, 512, 512);
        ctx.putImageData(geometryFrame, 0, 0);
      }
    },
    paint(result) {
      el("memory-link").hidden = !result.memory;
      geometryFrame = new ImageData(result.pixels, 512, 512);
      ctx.putImageData(geometryFrame, 0, 0);
      decoders = new Set(result.decoders);
      updateInspection();
      decoderStatus();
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
      el("native-status").textContent = "Decoder availability could not be checked.";
    }
  });

  function setField(key, value) {
    const next = clone(scene);
    const o = next.objects ? next.objects.find((o) => o.id === active) : next;
    const v = scene.objects ? bounded(key, value) : clamp(key, value);
    if (key === "azimuth" || key === "elevation") next[key] = v;
    else o[key] = v;
    return next;
  }
  for (const key of ["x", "y", "z", "angle", "azimuth", "elevation"]) {
    const input = el(key);
    input.addEventListener("input", () => {
      if (!rangeStart) rangeStart = snapshotState();
      const next = setField(key, Number(input.value));
      if (!same(next, scene)) {
        scene = next;
        changed();
      }
    });
    input.addEventListener("change", finishRange);
    input.addEventListener("blur", finishRange);
  }
  function finishRange() {
    if (rangeStart) {
      commit(rangeStart);
      rangeStart = null;
    }
  }
  function moveHistory(from, to) {
    finishRange();
    if (drag || !from.length) return;
    to.push(snapshotState());
    const state = from.pop();
    scene = state.scene;
    active = state.active;
    savePose();
    changed();
  }
  undo.addEventListener("click", () => moveHistory(history, future));
  redo.addEventListener("click", () => moveHistory(future, history));
  reset.addEventListener("click", () => {
    finishRange();
    apply(scene.objects ? multiDefaults : defaults, "jade");
  });
  document.querySelectorAll("button[data-object]").forEach((b) =>
    b.addEventListener("click", () => {
      finishRange();
      active = b.dataset.object;
      sync();
    })
  );
  el("scene-version").addEventListener("change", (event) => {
    finishRange();
    apply(event.target.value === "v1" ? defaults : multiDefaults, "jade");
  });
  const legacyPresets = {
    edge: {x: 151, y: 90, z: 80, azimuth: 180, elevation: 45},
    across: {x: 40, y: 94, z: 102, azimuth: 0, elevation: 45},
    table: {x: 45, y: 144, z: 65, azimuth: -75, elevation: 52}
  };
  function preset(name) {
    const next = clone(multiDefaults);
    if (name === "overlap") {
      Object.assign(next.objects[0], {x: 96, y: 96, z: 84, angle: 0});
      Object.assign(next.objects[1], {x: 96, y: 96, z: 50, angle: 0});
      Object.assign(next.objects[2], {x: 145, y: 45, z: 69, angle: -35});
      next.azimuth = 0;
      next.elevation = 55;
    } else {
      Object.assign(next.objects[0], {x: 48, y: 88, z: 88, angle: 0});
      Object.assign(next.objects[1], {x: 99, y: 88, z: 40, angle: 0});
      Object.assign(next.objects[2], {x: 145, y: 45, z: 69, angle: -35});
      next.azimuth = 0;
      next.elevation = 38;
      if (name === "edge") {
        Object.assign(next.objects[0], {x: 45, y: 95, z: 72, angle: -30});
        next.azimuth = -25;
        next.elevation = 56;
      }
    }
    return next;
  }
  document.querySelectorAll("[data-preset]").forEach((button) => {
    button.addEventListener("click", () => {
      finishRange();
      const name = button.dataset.preset;
      if (scene.objects && name === "edge") apply(preset(name), "jade");
      else if (legacyPresets[name] && scene.objects) {
        const next = clone(scene),
          o = next.objects.find((o) => o.id === active);
        Object.assign(o, {
          x: bounded("x", legacyPresets[name].x),
          y: bounded("y", legacyPresets[name].y),
          z: legacyPresets[name].z,
          angle: 0
        });
        next.azimuth = legacyPresets[name].azimuth;
        next.elevation = legacyPresets[name].elevation;
        apply(next);
      } else if (legacyPresets[name]) apply(legacyPresets[name], "jade");
      else apply(preset(name), "jade");
    });
  });
  function point(event) {
    const rect = canvas.getBoundingClientRect();
    return {
      x: ((event.clientX - rect.left) * 192) / rect.width,
      y: ((event.clientY - rect.top) * 192) / rect.height
    };
  }
  canvas.addEventListener("pointerdown", (event) => {
    if (drag || event.button !== 0) return;
    const p = point(event),
      hit = hitObject(scene, p.x, p.y);
    if (!hit) return;
    if (nativeVisible || decoding) {
      resetInspection();
      decoderStatus();
    }
    finishRange();
    active = hit;
    sync();
    const o = selected();
    drag = {id: event.pointerId, before: snapshotState(), dx: p.x - o.x, dy: p.y - o.y};
    canvas.setPointerCapture(event.pointerId);
    canvas.classList.add("dragging");
    event.preventDefault();
  });
  canvas.addEventListener("pointermove", (event) => {
    if (!drag || event.pointerId !== drag.id) return;
    const p = point(event),
      next = clone(scene),
      o = next.objects ? next.objects.find((o) => o.id === active) : next;
    const limit = scene.objects ? bounded : clamp;
    o.x = limit("x", p.x - drag.dx);
    o.y = limit("y", p.y - drag.dy);
    if (!same(next, scene)) {
      scene = next;
      changed();
    }
  });
  function endDrag(event, cancel) {
    if (!drag || event.pointerId !== drag.id) return;
    const before = drag.before;
    drag = null;
    canvas.classList.remove("dragging");
    if (cancel) {
      if (!same(before.scene, scene)) {
        scene = before.scene;
        active = before.active;
        changed();
      }
    } else commit(before);
  }
  canvas.addEventListener("pointerup", (event) => endDrag(event, false));
  canvas.addEventListener("pointercancel", (event) => endDrag(event, true));
  canvas.addEventListener("lostpointercapture", (event) => endDrag(event, true));
  canvas.addEventListener("keydown", (event) => {
    const d = {ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, -1], ArrowDown: [0, 1]}[event.key];
    if (!d || drag) return;
    event.preventDefault();
    finishRange();
    const next = clone(scene),
      o = next.objects ? next.objects.find((o) => o.id === active) : next;
    const limit = scene.objects ? bounded : clamp,
      step = event.shiftKey ? 5 : 1;
    o.x = limit("x", o.x + d[0] * step);
    o.y = limit("y", o.y + d[1] * step);
    apply(next);
  });
  document.addEventListener("keydown", (event) => {
    if (event.key === "Escape" && drag) {
      const id = drag.id;
      endDrag({pointerId: id}, true);
      if (canvas.hasPointerCapture(id)) canvas.releasePointerCapture(id);
      return;
    }
    if (event.key === "Escape" && rangeStart) {
      const before = rangeStart;
      rangeStart = null;
      if (!same(before.scene, scene)) {
        scene = before.scene;
        active = before.active;
        changed();
      }
      event.preventDefault();
      return;
    }
    if (!(event.ctrlKey || event.metaKey) || event.altKey || event.key.toLowerCase() !== "z" || drag) return;
    event.preventDefault();
    if (event.shiftKey) moveHistory(future, history);
    else moveHistory(history, future);
  });
  for (const [codec, button] of Object.entries(exportButtons)) {
    button.addEventListener("click", async () => {
      if (exporting || !available.has(codec)) return;
      const snapshot = clone(scene);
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
        const fields = snapshot.objects
          ? snapshot.objects.flatMap(o => [o.id, o.x, o.y, o.z, o.angle]).concat(snapshot.azimuth, snapshot.elevation)
          : keys.map(k => snapshot[k]);
        link.download = "scene-" + codec + "-" + fields.join("_") + ".f32";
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
  // Probe with a classic pose so older Studio servers can still render it.
  async function start() {
    let supportsObjects = true;
    try {
      const response = await fetch("/api/scene-lab/preview", {
        method: "POST",
        headers: {"Content-Type": "application/json"},
        body: JSON.stringify(defaults)
      });
      if (response.ok) supportsObjects = response.headers.get("X-Scene-Objects") === "2";
      await response.arrayBuffer();
    } catch (_) {
      /* The regular preview request reports connectivity failures. */
    }
    if (!supportsObjects) {
      if (scene.objects) {
        const jade = scene.objects[0];
        scene = {x: jade.x, y: jade.y, z: jade.z, azimuth: scene.azimuth, elevation: scene.elevation};
      }
      el("scene-version").querySelector('[value="v2"]').disabled = true;
      document
        .querySelectorAll('[data-preset="overlap"], [data-preset="cast"]')
        .forEach((b) => (b.disabled = true));
    }
    changed();
  }
  start();
})();
