(function (root) {
  "use strict";
  const IDS = ["ninja", "box"], SIZE = 12, MAX = 20, STEP = 16;
  const DEFAULT = {ninja: {x: 2, y: 4, z: 1}, box: {x: 18, y: 15, z: 2}};
  const clone = s => ({...s, ...Object.fromEntries(IDS.map(id => [id, {...s[id]}]))});
  const clamp = n => Math.max(0, Math.min(MAX, Math.round(n)));
  const other = id => id === "ninja" ? "box" : "ninja";
  function overlap(a, b) {
    return Math.max(0, SIZE - Math.abs(a.x - b.x)) * Math.max(0, SIZE - Math.abs(a.y - b.y));
  }
  function front(s) { return s.ninja.z > s.box.z ? "ninja" : "box"; }
  function visibility(s, id) {
    return front(s) === id ? 1 : 1 - overlap(s[id], s[other(id)]) / (SIZE * SIZE);
  }
  function bringFront(s, id) {
    const n = clone(s); n[id].z = 2; n[other(id)].z = 1; return n;
  }
  function cover(s, id) {
    const n = bringFront(s, other(id));
    n[other(id)].x = n[id].x; n[other(id)].y = n[id].y; return n;
  }
  function reveal(s, id) {
    if (!overlap(s[id], s[other(id)])) return clone(s);
    const n = clone(s), p = s[id], obstacle = s[other(id)];
    let best = Infinity;
    for (let y = 0; y <= MAX; y++) for (let x = 0; x <= MAX; x++) {
      if (overlap({x, y}, obstacle)) continue;
      const distance = (x - p.x) ** 2 + (y - p.y) ** 2;
      if (distance < best) { best = distance; n[id].x = x; n[id].y = y; }
    }
    // A central obstacle can leave no room for a second square. Move both
    // memories the shortest combined distance in that case.
    if (best === Infinity) {
      for (let oy = 0; oy <= MAX; oy++) for (let ox = 0; ox <= MAX; ox++) {
        for (let y = 0; y <= MAX; y++) for (let x = 0; x <= MAX; x++) {
          if (overlap({x, y}, {x: ox, y: oy})) continue;
          const distance = (x - p.x) ** 2 + (y - p.y) ** 2 +
            (ox - obstacle.x) ** 2 + (oy - obstacle.y) ** 2;
          if (distance < best) {
            best = distance; n[id].x = x; n[id].y = y;
            n[other(id)].x = ox; n[other(id)].y = oy;
          }
        }
      }
    }
    return n;
  }
  // Alpha masks are in image pixels, independent of the token-grid pose.
  function alphaAt(mask, x, y) {
    x = Math.floor(x); y = Math.floor(y);
    return !mask || x < 0 || y < 0 || x >= 192 || y >= 192 ? 0 : mask[y * 192 + x] / 255;
  }
  function pixelAlpha(s, masks, id, x, y) {
    return alphaAt(masks[id], x - s[id].x * STEP, y - s[id].y * STEP);
  }
  function cutoutHit(s, masks, x, y) {
    if (s.cover && s.cover !== "none") {
      const p = s[s.cover], dx = x - p.x * STEP, dy = y - p.y * STEP;
      if (dx >= 0 && dy >= 0 && dx < 192 && dy < 192) return null;
    }
    const top = front(s);
    return [top, other(top)].find(id => pixelAlpha(s, masks, id, x, y) > 0) || null;
  }
  function cutoutVisibility(s, masks, id) {
    const p = s[id], top = front(s), above = other(id);
    let total = 0, visible = 0;
    for (let y = 0; y < 192; y++) for (let x = 0; x < 192; x++) {
      const a = alphaAt(masks[id], x, y);
      if (!a) continue;
      total += a;
      const gx = x + p.x * STEP, gy = y + p.y * STEP;
      if (s.cover && s.cover !== "none") {
        const c = s[s.cover];
        if (gx >= c.x * STEP && gy >= c.y * STEP &&
            gx < c.x * STEP + 192 && gy < c.y * STEP + 192) continue;
      }
      visible += a * (top === id ? 1 : 1 - pixelAlpha(s, masks, above, gx, gy));
    }
    return total ? visible / total : 0;
  }
  const api = {alphaAt, pixelAlpha, cutoutHit, cutoutVisibility, IDS, SIZE, MAX, STEP, DEFAULT, clone, clamp, other, overlap, front, visibility, bringFront, cover, reveal};
  if (typeof module !== "undefined" && module.exports) module.exports = api;
  if (!root.document) return;
  const $ = id => root.document.getElementById(id);
  const canvas = $("memory-canvas"), ctx = canvas.getContext("2d");
  const buttons = [...root.document.querySelectorAll("[data-object]")];
  let scene = {...clone(DEFAULT), background: "slate", cover: "none"}, selected = "ninja", undo = [], redo = [], drag = null;
  let images = null, cutouts = null, masks = null, capability = false, initialized = false, assetsReady = false, assetSeq = 0, revision = 0, nativeSeq = 0, nativeUrl = null, decoding = false;
  const codec = () => $("codec").value;
  const base = () => "/api/scene-lab/memory/" + codec() + "/";
  const isCutout = () => $("assembly").value === "cutout" && capability;
  const mode = () => isCutout() ? "cutout-" : $("assembly").value === "raw" ? "raw-" : "";
  const payload = () => isCutout() ? clone(scene) : Object.fromEntries(IDS.map(id => [id, {...scene[id]}]));
  const currentVisibility = id => isCutout() && masks ? cutoutVisibility(scene, masks, id) : visibility(scene, id);
  const name = id => id === "ninja" ? "Ninja" : "Box";
  const equal = (a, b) => JSON.stringify(a) === JSON.stringify(b);
  function invalidate() {
    revision++; nativeSeq++;
    if (nativeUrl) { URL.revokeObjectURL(nativeUrl); nativeUrl = null; }
    $("native-image").hidden = true; $("native-image").removeAttribute("src");
    $("native-placeholder").hidden = false;
    $("native-status").textContent = "Scene changed. Decode to inspect the current pose.";
  }
  function render() {
    ctx.clearRect(0, 0, 512, 512);
    if (images) {
      const active = isCutout() && cutouts ? cutouts : images;
      ctx.drawImage(isCutout() && cutouts ? cutouts[scene.background] : images.background, 0, 0, 512, 512);
      const top = front(scene);
      for (const id of [other(top), top]) {
        const p = scene[id];
        ctx.drawImage(active[id], p.x * STEP, p.y * STEP);
      }
      if (isCutout() && cutouts && scene.cover !== "none") {
        const p = scene[scene.cover];
        ctx.drawImage(cutouts.shutter, p.x * STEP, p.y * STEP);
      }
    }
    const stored = $("stored-crop").getContext("2d");
    stored.clearRect(0, 0, 192, 192);
    if (images) stored.drawImage(isCutout() && cutouts ? cutouts[selected] : images[selected], 0, 0);
    $("source-frame").textContent = selected === "ninja" ? "IMG_6322 · 072" : "IMG_6321 · 044";
    const p = scene[selected], outline = $("memory-outline");
    outline.style.left = (p.x / 32 * 100) + "%";
    outline.style.top = (p.y / 32 * 100) + "%";
    outline.style.width = outline.style.height = (SIZE / 32 * 100) + "%";
    for (const b of buttons) {
      b.setAttribute("aria-pressed", String(b.dataset.object === selected));
      const v = currentVisibility(b.dataset.object);
      b.textContent = name(b.dataset.object) + (v === 0 ? " · hidden" : "");
    }
    for (const axis of ["x", "y"]) {
      $(axis).value = p[axis]; $(axis + "-value").textContent = p[axis];
    }
    $("z-value").textContent = p.z === 2 ? "Front" : "Back";
    const v = currentVisibility(selected);
    $("visibility").textContent = name(selected) + " · " + (v === 0 ? "Fully occluded" : v === 1 ? "Fully visible" : Math.round(v * 100) + "% visible") + (images ? " · Memory retained" : "");
    $("undo").disabled = !undo.length; $("redo").disabled = !redo.length;
    $("front").disabled = front(scene) === selected;
    $("reveal").disabled = isCutout() ? scene.cover === "none" : overlap(scene.ninja, scene.box) === 0;
    $("cover").disabled = isCutout() && scene.cover === selected;
    $("background-controls").hidden = !isCutout();
    $("background").value = scene.background;
    $("proxy-note").textContent = isCutout()
      ? "The proxy composites 2D cutouts and an optional shutter. The native view selects independently decoded features before the final VAE projection."
      : "The layout proxy places decoded 2D crops over a background for immediate interaction. The native view below decodes one assembled latent grid.";
    $("cover-note").textContent = isCutout()
      ? "Place an opaque shutter over the selected object. Reveal removes the shutter without moving either object."
      : "Cover the selected object with the other memory. Reveal separates the objects while keeping both stored.";
    $("source-note").textContent = isCutout()
      ? "The box uses its entire rectified face. The ninja uses a fixed silhouette inferred at import. The shutter masks a square region."
      : "Each square includes the original surroundings. Four rings of neutral padding are encoded once with each crop and blended only on empty background cells.";
    $("export-note").textContent = isCutout()
      ? "Object saves a 12 × 12 float32 code. The mask stays in Studio. Scene saves a portable .slm package with the background, visible codes and feature index map. Fully hidden layers have zeroed slots."
      : "Save the original 12 × 12 observation, the 20 × 20 observation with context, or the current 32 × 32 scene as float32.";
    $("export-context").hidden = isCutout();
    $("export-title").textContent = isCutout() ? "Memory exports" : "Raw latent exports";
    $("native-hint").textContent = isCutout()
      ? "The first decode prepares the feature cache and may take longer. Native output can differ from the layout proxy."
      : "Decode the assembled latent grid to inspect the codec output.";
  }
  function record(next) {
    if (equal(scene, next)) return;
    undo.push(clone(scene)); redo = []; scene = clone(next); invalidate(); render();
  }
  function loadImage(url) {
    return new Promise((resolve, reject) => {
      const im = new Image(); im.onload = () => resolve(im);
      im.onerror = () => reject(new Error("Memory preview unavailable")); im.src = url;
    });
  }
  function maskFromImage(im) {
    const c = root.document.createElement("canvas"); c.width = c.height = 192;
    const context = c.getContext("2d", {willReadFrequently: true});
    context.drawImage(im, 0, 0);
    const rgba = context.getImageData(0, 0, 192, 192).data;
    return Uint8Array.from({length: 192 * 192}, (_, i) => rgba[i * 4 + 3]);
  }
  async function loadAssets() {
    const seq = ++assetSeq, path = base(); images = cutouts = masks = null; assetsReady = false;
    $("decode").disabled = true;
    capability = false; render();
    $("layout-status").textContent = "Loading memories…";
    try {
      const response = await fetch(path + "background.png");
      if (!response.ok) throw failure(response);
      const available = response.headers.get("X-Scene-Cutout") === "1";
      const backgroundBlob = await response.blob();
      if (seq !== assetSeq) return;
      const option = $("assembly").querySelector('[value="cutout"]');
      option.hidden = !available; option.disabled = !available;
      if (!available && $("assembly").value === "cutout") $("assembly").value = "context";
      if (available && !initialized) {
        $("assembly").value = "cutout"; initialized = true; invalidate();
      }
      const url = URL.createObjectURL(backgroundBlob);
      let legacy;
      try {
        const [background, ninja, box] = await Promise.all([
          loadImage(url), ...IDS.map(id => loadImage(path + id + ".png"))
        ]);
        legacy = {background, ninja, box};
      } finally { URL.revokeObjectURL(url); }
      if (seq !== assetSeq) return;
      images = legacy;
      if (available) {
        try {
          const [slate, sand, ninja, box, shutter] = await Promise.all(
            ["slate", "sand", "ninja-cutout", "box-cutout", "shutter"].map(id => loadImage(path + id + ".png"))
          );
          if (seq !== assetSeq) return;
          cutouts = {slate, sand, ninja, box, shutter};
          masks = {ninja: maskFromImage(ninja), box: maskFromImage(box)};
          capability = true;
        } catch (e) {
          if (seq !== assetSeq) return;
          $("assembly").value = "context"; option.hidden = option.disabled = true;
          $("layout-status").textContent = "Cutouts unavailable · Legacy crops ready";
          assetsReady = true; $("decode").disabled = decoding; render(); return;
        }
      }
      if (seq !== assetSeq) return;
      assetsReady = true; render(); $("decode").disabled = decoding;
      $("layout-status").textContent = capability ? "Cutout proxy · Ready" : "Decoded crop proxy · Ready";
    } catch (e) {
      if (seq === assetSeq) $("layout-status").textContent = e.message + ". Change codec to retry.";
    }
  }
  function choose(id) { selected = id; render(); }
  buttons.forEach(b => b.addEventListener("click", () => choose(b.dataset.object)));
  $("undo").addEventListener("click", () => {
    if (!undo.length) return;
    redo.push(clone(scene)); scene = undo.pop(); invalidate(); render();
  });
  $("redo").addEventListener("click", () => {
    if (!redo.length) return;
    undo.push(clone(scene)); scene = redo.pop(); invalidate(); render();
  });
  $("reset").addEventListener("click", () => record({...clone(DEFAULT), background: "slate", cover: "none"}));
  $("front").addEventListener("click", () => record(bringFront(scene, selected)));
  $("cover").addEventListener("click", () => record(isCutout() ? {...clone(scene), cover: selected} : cover(scene, selected)));
  $("reveal").addEventListener("click", () => record(isCutout() ? {...clone(scene), cover: "none"} : reveal(scene, selected)));
  $("background").addEventListener("change", () => record({...clone(scene), background: $("background").value}));
  for (const axis of ["x", "y"]) {
    let before = null;
    $(axis).addEventListener("input", () => {
      if (!before) before = clone(scene);
      scene[selected][axis] = clamp(Number($(axis).value)); invalidate(); render();
    });
    $(axis).addEventListener("change", () => {
      if (before && !equal(before, scene)) { undo.push(before); redo = []; }
      before = null; render();
    });
  }
  function point(e) {
    const r = canvas.getBoundingClientRect();
    return {x: (e.clientX - r.left) * 32 / r.width, y: (e.clientY - r.top) * 32 / r.height};
  }
  function hit(p, id) {
    const a = scene[id]; return p.x >= a.x && p.y >= a.y && p.x < a.x + SIZE && p.y < a.y + SIZE;
  }
  canvas.addEventListener("pointerdown", e => {
    if (e.button !== 0 || drag) return;
    const p = point(e), top = front(scene);
    const id = isCutout() && masks ? cutoutHit(scene, masks, p.x * STEP, p.y * STEP)
      : hit(p, top) ? top : hit(p, other(top)) ? other(top) : null;
    if (!id) return;
    choose(id); drag = {id, pointer: e.pointerId, p, before: clone(scene)};
    canvas.setPointerCapture(e.pointerId); canvas.classList.add("dragging");
  });
  canvas.addEventListener("pointermove", e => {
    if (!drag || drag.pointer !== e.pointerId) return;
    const p = point(e), old = drag.before[drag.id];
    const x = clamp(old.x + p.x - drag.p.x), y = clamp(old.y + p.y - drag.p.y);
    if (scene[drag.id].x !== x || scene[drag.id].y !== y) {
      scene[drag.id].x = x; scene[drag.id].y = y; invalidate(); render();
    }
  });
  function endDrag(e, cancel) {
    if (!drag || drag.pointer !== e.pointerId) return;
    if (cancel) { scene = drag.before; invalidate(); }
    else if (!equal(drag.before, scene)) { undo.push(drag.before); redo = []; }
    drag = null; canvas.classList.remove("dragging"); render();
  }
  canvas.addEventListener("pointerup", e => endDrag(e, false));
  canvas.addEventListener("pointercancel", e => endDrag(e, true));
  canvas.addEventListener("lostpointercapture", e => endDrag(e, false));
  canvas.addEventListener("keydown", e => {
    const dirs = {ArrowLeft: ["x", -1], ArrowRight: ["x", 1], ArrowUp: ["y", -1], ArrowDown: ["y", 1]};
    if (!dirs[e.key]) return;
    e.preventDefault(); const [axis, d] = dirs[e.key], n = clone(scene);
    n[selected][axis] = clamp(n[selected][axis] + d); record(n);
  });
  root.document.addEventListener("keydown", e => {
    if (!(e.ctrlKey || e.metaKey) || e.key.toLowerCase() !== "z" || /INPUT|SELECT|TEXTAREA/.test(e.target.tagName)) return;
    e.preventDefault(); $(e.shiftKey ? "redo" : "undo").click();
  });
  $("assembly").addEventListener("change", () => { invalidate(); render(); });
  $("codec").addEventListener("change", () => { invalidate(); loadAssets(); });
  function failure(r) {
    return new Error(r.status === 409 ? "Decoder busy. Retry shortly." :
      r.status === 503 ? "Codec unavailable." : "Request failed (" + r.status + ").");
  }
  $("decode").addEventListener("click", async () => {
    if (decoding) return;
    const seq = ++nativeSeq, rev = revision, path = base(), pose = payload();
    decoding = true; $("decode").disabled = true;
    $("native-status").textContent = isCutout() ? "Preparing features and decoding native scene…" : "Decoding native scene…";
    try {
      const r = await fetch(path + mode() + "decode", {method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify(pose)});
      if (!r.ok) throw failure(r);
      const blob = await r.blob();
      if (seq !== nativeSeq || rev !== revision) return;
      if (nativeUrl) URL.revokeObjectURL(nativeUrl);
      nativeUrl = URL.createObjectURL(blob); $("native-image").src = nativeUrl;
      $("native-image").hidden = false; $("native-placeholder").hidden = true;
      $("native-status").textContent = "Native " + codec() + " decode · Current pose";
    } catch (e) { if (seq === nativeSeq) $("native-status").textContent = e.message; }
    finally { decoding = false; $("decode").disabled = !assetsReady; }
  });
  async function download(object, contextual = false) {
    const id = selected, c = codec(), pose = payload(), rev = revision;
    const status = $("export-status");
    const layered = isCutout() && !object;
    const key = object ? id + (isCutout() ? "-cutout" : contextual ? "-context" : "") : mode() + "scene";
    status.textContent = "Preparing export…";
    try {
      const r = await fetch("/api/scene-lab/memory/" + c + "/" + (object ? key + ".f32" : mode() + "latent"),
        object ? {} : {method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify(pose)});
      if (!r.ok) throw failure(r);
      const blob = await r.blob();
      if (rev !== revision) { status.textContent = "Scene changed. Export again."; return; }
      const url = URL.createObjectURL(blob), a = root.document.createElement("a");
      a.href = url; a.download = c + "-" + key + (layered ? ".slm" : ".f32"); a.click();
      setTimeout(() => URL.revokeObjectURL(url), 1000);
      status.textContent = "Exported " + c + " " + key + ".";
    } catch (e) { status.textContent = e.message; }
  }
  $("export-object").addEventListener("click", () => download(true));
  $("export-context").addEventListener("click", () => download(true, true));
  $("export-scene").addEventListener("click", () => download(false));
  render(); loadAssets();
})(typeof window !== "undefined" ? window : globalThis);
