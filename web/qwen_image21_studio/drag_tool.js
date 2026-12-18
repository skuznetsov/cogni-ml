(() => {
  "use strict";

  const get = (id) => document.getElementById("drag-" + id);
  const dialog = get("dialog"), photo = get("photo"), overlay = get("overlay");
  const ink = overlay.getContext("2d"), image = photo.getContext("2d");
  const buttons = Array.from(dialog.querySelectorAll("[data-drag-mode]"));
  const warp = globalThis.DragWarp;
  let session = null;
  // Aborting fetch does not release Studio's native job slot. Drain the
  // previous response even after a reset or reopen, then run only the latest.
  let querying = false;

  function message(value, error = false) {
    const status = get("status");
    if (status.textContent !== value) status.textContent = value;
    status.classList.toggle("is-error", error);
  }

  function controls(s) {
    const waiting = s.saving || s.pending || s.down;
    for (const button of buttons) {
      const pressed = button.dataset.dragMode === s.mode;
      button.classList.toggle("is-active", pressed);
      button.setAttribute("aria-pressed", String(pressed));
      button.disabled = Boolean(waiting || (button.dataset.dragMode === "move" && !s.mask && !get("sam").checked));
    }
    get("refine").hidden = !s.points.length;
    for (const [name, label] of [["include", 1], ["exclude", 0]]) {
      get(name).setAttribute("aria-pressed", String(s.refine === label));
      get(name).disabled = Boolean(waiting || s.points.length >= s.maxPoints);
    }
    overlay.style.cursor = s.refine != null || s.placing ? "crosshair" : s.down ? "grabbing" : "grab";
    get("apply").disabled = Boolean(waiting || !s.changed || s.refine != null);
    get("pin").disabled = Boolean(waiting || s.changed || s.refine != null);
    get("pin").textContent = s.pin ? "Clear pivot" : s.placing ? "Click a pivot" : "Set pivot";
    get("pin").setAttribute("aria-pressed", String(Boolean(s.placing || s.pin)));
    get("reset").disabled = Boolean(s.saving);
    get("cancel").disabled = Boolean(s.saving);
    get("radius").disabled = get("clean").disabled = Boolean(waiting);
    get("texture").disabled = get("shadow").disabled = Boolean(waiting || !get("clean").checked ||
      (!s.mask && !get("sam").checked) || (s.changed ? s.op.mode !== "move" : ["rotate", "bend"].includes(s.mode)));
    get("sam").disabled = Boolean(s.initial || !s.segment || waiting || s.changed);
    get("distance").textContent = radius(s) + " px";
  }

  function radius(s) {
    return Math.max(1, Math.round(Math.min(s.w, s.h) * get("radius").value / 100));
  }

  function show(s, pixels) {
    image.putImageData(new ImageData(pixels, s.w, s.h), 0, 0);
  }

  function mark(s) {
    ink.clearRect(0, 0, s.w, s.h);
    const scale = s.w / Math.max(1, overlay.getBoundingClientRect().width);
    function dot(point, color) {
      ink.beginPath();
      ink.arc(point.x, point.y, 5 * scale, 0, 2 * Math.PI);
      ink.fillStyle = color;
      ink.fill();
      ink.lineWidth = 1.5 * scale;
      ink.strokeStyle = "white";
      ink.stroke();
    }
    const mask = s.hover?.mask || s.mask;
    if (mask && (!s.changed || s.refine != null) && !s.down) {
      const data = ink.createImageData(s.w, s.h);
      for (let i = 0; i < mask.length; i++) {
        if (!mask[i]) continue;
        const edge = i % s.w === 0 || (i + 1) % s.w === 0 ||
          !mask[i - 1] || !mask[i + 1] || !mask[i - s.w] || !mask[i + s.w];
        const offset = 4 * i;
        data.data[offset] = 109;
        data.data[offset + 1] = 239;
        data.data[offset + 2] = 181;
        data.data[offset + 3] = edge ? 245 : s.hover ? 56 : 32;
      }
      ink.putImageData(data, 0, 0);
    }
    if (s.refine != null) {
      for (const p of s.points) dot(p, p.label ? "#355f4e" : "#cc5b39");
    } else if (s.pin) dot(s.pin, "#cc5b39");
    if (s.down && s.gesture) dot(s.gesture, "#355f4e");
  }

  function render(s) {
    if (s.pending || !s.gesture || !s.state) return;
    const g = s.gesture;
    const pin = s.pin;
    s.op = warp.suggest(s.state, { ...g, mode: s.mode, pin, radius: radius(s),
      clean: get("clean").checked, shadow: get("shadow").checked, texture: get("texture").checked });
    s.changed = Math.hypot(g.dx, g.dy) >= 2 && (s.op.mode !== "rotate" || Math.abs(s.op.angle) > 0.0001);
    const result = s.changed ? warp.render(s.state, s.op) : s.src;
    if (!s.down && s.changed) s.changed = result.some((value, i) => value !== s.src[i]);
    show(s, s.refine != null ? s.src : result);
    mark(s);
    const description = { move: "Move", rotate: "Rotate " + Math.round(s.op.angle * 180 / Math.PI) + "°", bend: "Bend" };
    if (s.refine != null) {
      message(s.refine ? "Click the missing part on the original." : "Click a part to leave out on the original.");
    } else if (s.changed) {
      const shadow = s.op.mode === "move" && s.op.clean && s.op.shadow
        ? (s.state.shadow ? " · soft shadow" : " · no clear shadow") : "";
      const layer = s.op.shadow && s.state.shadow ? s.state.shadow.texture : s.state.texture;
      const texture = s.op.mode === "move" && s.op.clean && s.op.texture
        ? (layer ? " · " + layer.kind : " · no texture match") : "";
      message(description[s.op.mode] + " · " +
        (s.mask ? "selection" : "local area") + " · " + g.dx + ", " + g.dy + " px" + shadow + texture);
    } else {
      message(s.mask ? "Selection ready. Drag inside the outline." : "Drag to preview a local change.");
    }
    controls(s);
  }

  function reset(s) {
    if (s.down && overlay.hasPointerCapture(s.pointer)) overlay.releasePointerCapture(s.pointer);
    Object.assign(s, { down: false, pending: false, query: null, hover: null, changed: false, pin: null, placing: false,
      gesture: null, op: null, state: null, mask: s.initial || (get("sam").checked ? s.cached : null), points: [], refine: null, mode: "auto" });
    show(s, s.src);
    mark(s);
    controls(s);
    idleMessage(s);
  }

  function idleMessage(s) {
    message(s.mask ? "The current selection is ready to move." :
      get("sam").checked ? "Hover to preview or drag to select." : "Drag anywhere to begin.");
  }

  function close(s) {
    session = null;
    dialog.close();
    photo.width = overlay.width = 1;
    photo.height = overlay.height = 1;
  }

  function point(e, s) {
    const r = overlay.getBoundingClientRect();
    return {
      x: Math.max(0, Math.min(s.w - 1, Math.floor((e.clientX - r.left) * s.w / r.width))),
      y: Math.max(0, Math.min(s.h - 1, Math.floor((e.clientY - r.top) * s.h / r.height)))
    };
  }

  function usable(mask, s, x, y) {
    if (!mask || mask.length !== s.w * s.h || !mask[y * s.w + x]) return false;
    let count = 0;
    for (let i = 0; i < mask.length; i++) if (mask[i]) count++;
    return count >= 12 && count < mask.length * 0.88;
  }

  function samePoint(a, b) {
    return a && a.x === b.x && a.y === b.y;
  }

  function identify(s, points, hover = false) {
    if (s.query?.hover && points.length === 1 && samePoint(s.query.points[0], points[0])) {
      // A press can claim an in-flight preview without waiting for another encode.
      s.query.hover = hover;
    } else {
      s.query = { points, hover };
    }
    if (!hover) {
      s.pending = true;
      controls(s);
      message("SAM 3 is finding the object. You can release the pointer.");
    } else {
      message("Finding the object…");
    }
    if (!querying) void runQuery(s);
  }

  async function runQuery(s) {
    querying = true;
    const query = s.query;
    const { points } = query;
    try {
      const mask = await s.segment(points);
      if (session !== s || query !== s.query) return;
      const grip = query.hover ? points[0] : s.gesture;
      if (!usable(mask, s, grip.x, grip.y)) {
        if (!query.hover) throw new Error("No distinct object found. Refine the mask or turn off SAM 3.");
        message("Try pointing closer to the center of an object.");
        return;
      }
      if (query.hover) {
        s.hover = { mask, points };
        mark(s);
        message("Drag the highlight or click to refine.");
        return;
      }
      s.state = warp.prepare(s.src, s.w, s.h, mask);
      s.mask = mask;
      s.points = points;
      s.refine = null;
      s.pending = false;
      render(s);
    } catch (error) {
      if (session !== s || query !== s.query) return;
      if (!query.hover) {
        if (s.refine == null) reset(s);
        else {
          s.refine = null;
          s.pending = false;
          render(s);
        }
      }
      message(error.message, true);
    } finally {
      if (s.query === query) s.query = null;
      querying = false;
      if (session?.query) void runQuery(session);
    }
  }

  function clearHover(s) {
    if (!s || (!s.hover && !s.query?.hover)) return;
    if (s.query?.hover) s.query = null;
    if (s.hover) {
      s.hover = null;
      mark(s);
    }
    idleMessage(s);
  }

  overlay.addEventListener("pointermove", (e) => {
    const s = session;
    if (!s || s.down || s.pending || s.saving || s.changed || s.placing || s.refine != null ||
        s.initial || s.points.length || !s.segment || !get("sam").checked || e.pointerType !== "mouse" || !e.isPrimary) return;
    if (e.buttons || e.shiftKey) return clearHover(s);
    const p = point(e, s);
    const i = p.y * s.w + p.x;
    if (s.hover?.mask[i] || samePoint(s.query?.points[0], p)) return;
    if (s.mask?.[i]) return clearHover(s);
    if (s.hover) {
      s.hover = null;
      mark(s);
    }
    identify(s, [{ ...p, label: 1 }], true);
  });
  overlay.addEventListener("pointerleave", () => clearHover(session));

  overlay.addEventListener("pointerdown", (e) => {
    const s = session;
    if (!s || s.down || s.pending || s.saving || e.button !== 0 || !e.isPrimary) return;
    const { x, y } = point(e, s);
    if (s.refine != null) {
      identify(s, [...s.points, { x, y, label: s.refine }]);
      return;
    }
    if (!s.changed && (s.placing || e.shiftKey)) {
      clearHover(s);
      s.pin = { x, y };
      s.placing = false;
      mark(s);
      controls(s);
      message("Pivot set. Pull another point around it.");
      return;
    }
    overlay.setPointerCapture(e.pointerId);
    s.pointer = e.pointerId;
    s.down = true;
    s.start = { x, y };
    if (s.changed) {
      // Continuing the same draft always samples the immutable source.
      s.offset = { x: s.gesture.dx, y: s.gesture.dy };
    } else {
      s.offset = { x: 0, y: 0 };
      s.gesture = { x, y, dx: 0, dy: 0 };
      if (s.hover?.mask[y * s.w + x]) {
        s.mask = s.hover.mask;
        s.points = s.hover.points;
        s.state = null;
      }
      s.hover = null;
      if (s.mask?.[y * s.w + x]) {
        s.query = null;
      } else {
        if (s.initial) {
          s.down = false;
          overlay.releasePointerCapture(e.pointerId);
          message("Drag inside the existing mask, or clear it in the workbench first.", true);
          return;
        }
        s.mask = s.state = null;
        s.points = [];
        if (get("sam").checked) identify(s, [{ x, y, label: 1 }]);
      }
      if (!s.pending && !s.state) s.state = warp.prepare(s.src, s.w, s.h, s.mask);
    }
    controls(s);
    mark(s);
  });

  function track(e) {
    const s = session;
    if (!s?.down || e.pointerId !== s.pointer) return;
    const p = point(e, s);
    s.gesture.dx = s.offset.x + p.x - s.start.x;
    s.gesture.dy = s.offset.y + p.y - s.start.y;
    if (e.type === "pointerup") s.down = false;
    render(s);
  }
  overlay.addEventListener("pointermove", track);
  overlay.addEventListener("pointerup", track);
  for (const name of ["pointercancel", "lostpointercapture"]) {
    overlay.addEventListener(name, (e) => {
      if (session?.down && e.pointerId === session.pointer) reset(session);
    });
  }
  for (const button of buttons) button.addEventListener("click", () => {
    session.mode = button.dataset.dragMode;
    controls(session);
    render(session);
  });
  get("radius").addEventListener("input", () => { controls(session); render(session); });
  get("clean").addEventListener("change", () => { controls(session); render(session); });
  for (const name of ["texture", "shadow"]) get(name).addEventListener("change", () => render(session));
  get("sam").addEventListener("change", () => reset(session));
  for (const [name, label] of [["include", 1], ["exclude", 0]]) {
    get(name).addEventListener("click", () => {
      const s = session;
      s.placing = false;
      s.refine = s.refine === label ? null : label;
      render(s);
    });
  }
  get("pin").addEventListener("click", () => {
    const s = session;
    clearHover(s);
    s.placing = !s.placing && !s.pin;
    s.pin = null;
    controls(s);
    mark(s);
    message(s.placing ? "Click the point that should stay fixed." : "Drag to preview.");
  });
  get("reset").addEventListener("click", () => reset(session));
  get("cancel").addEventListener("click", () => close(session));
  dialog.addEventListener("cancel", (e) => { e.preventDefault(); if (!session.saving) close(session); });
  get("apply").addEventListener("click", async () => {
    const s = session;
    if (!s?.changed || s.pending || s.down || s.saving) return;
    s.saving = true;
    controls(s);
    message("Saving a new revision…");
    try {
      const blob = await new Promise((resolve) => photo.toBlob(resolve, "image/png"));
      if (!blob) throw new Error("Could not encode the preview.");
      await s.save(blob, warp.shiftedMask(s.state, s.op));
      close(s);
    } catch (error) {
      s.saving = false;
      controls(s);
      message(error.message, true);
    }
  });

  globalThis.StudioDrag = {
    open({ src, w, h, mask, cached, maxPoints, segment, save }) {
      if (session) return;
      photo.width = overlay.width = w;
      photo.height = overlay.height = h;
      session = { src, w, h, initial: mask, cached, maxPoints, segment, save };
      get("sam").checked = Boolean(segment && !mask);
      get("clean").checked = get("shadow").checked = get("texture").checked = Boolean(segment && !mask);
      get("help").textContent = mask ? "The active mask defines the moving area. Applying clears the paint mask." :
        segment ? "Hover to highlight an object. Click to refine it or drag right away. Turn off SAM 3 for a local bend." :
          "SAM 3 is offline. Paint a mask first to move an object, or drag to bend locally.";
      dialog.showModal();
      reset(session);
    }
  };
})();
