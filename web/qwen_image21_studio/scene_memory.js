(function (root) {
  "use strict";
  const IDS = ["ninja", "box"], SIZE = 12, MAX = 20, STEP = 16;
  const DEFAULT = {ninja: {x: 2, y: 4, z: 1}, box: {x: 18, y: 15, z: 2}};
  const clone = s => ({...s, ...Object.fromEntries(IDS.map(id => [id, {...s[id]}]))});
  const clamp = n => Math.max(0, Math.min(MAX, Math.round(n)));
  const fine = n => Math.max(0, Math.min(MAX, Math.round(n * 64) / 64));
  const bendValue = n => Math.max(-55, Math.min(35, Math.round(n)));
  const degrees = 180 / Math.PI;
  function parseRig(raw) {
    try {
      const r = typeof raw === "string" ? JSON.parse(raw) : raw;
      const point = p => p && Number.isFinite(p.x) && Number.isFinite(p.y) &&
        p.x >= 0 && p.x < 192 && p.y >= 0 && p.y < 192;
      if (!r || !["elbow", "palm", "shoulder", "body"].every(k => point(r[k])) ||
          ![1, -1].includes(r.side) || !Number.isFinite(r.radius) || r.radius <= 0 || r.radius > 272 ||
          !Number.isFinite(r.limit_y) || r.limit_y <= 0 || r.limit_y > 192 ||
          !Number.isFinite(r.root_x) || r.root_x < 0 || r.root_x > 192) return null;
      const dx = r.side * (r.palm.x - r.elbow.x), dy = r.palm.y - r.elbow.y;
      if (dx <= 0 || Math.abs(dy) > 0.6 * dx || Math.hypot(dx, dy) > r.radius ||
          r.side * (r.elbow.x - r.root_x) <= 0 || Math.max(r.elbow.y, r.palm.y) >= r.limit_y ||
          [r.shoulder, r.body].some(p => r.side * (p.x - r.root_x) >= 0)) return null;
      return r;
    } catch { return null; }
  }
  function bendPoint(x, y, bend, rig, inverse = true) {
    if (!bend || !rig) return {x, y};
    const inCorridor = (x, y) => rig.side * (x - rig.root_x) >= 0 && y < rig.limit_y;
    if (!inCorridor(x, y)) return {x, y};
    const dx = rig.side * (x - rig.elbow.x), dy = y - rig.elbow.y, r = Math.hypot(dx, dy);
    const theta = Math.atan2(dy, dx) * degrees;
    if (r > rig.radius || Math.abs(theta) > 115) return {x, y};
    const dest = [-115, -32 + bend, 32 + bend, 115], src = [-115, -32, 32, 115];
    const from = inverse ? dest : src, to = inverse ? src : dest;
    let i = 0;
    while (i < 2 && theta > from[i + 1]) i++;
    const a = (to[i] + (theta - from[i]) * (to[i + 1] - to[i]) / (from[i + 1] - from[i])) / degrees;
    const q = {x: rig.elbow.x + rig.side * r * Math.cos(a), y: rig.elbow.y + r * Math.sin(a)};
    return inverse && !inCorridor(q.x, q.y) ? null : q;
  }
  const warpedMasks = new WeakMap();
  function warpedMask(mask, bend, rig) {
    if (!mask || !bend || !rig) return mask;
    let byRig = warpedMasks.get(mask);
    if (!byRig) { byRig = new WeakMap(); warpedMasks.set(mask, byRig); }
    let cache = byRig.get(rig);
    if (!cache) { cache = new Map(); byRig.set(rig, cache); }
    if (!cache.has(bend)) {
      const out = new Uint8Array(192 * 192);
      for (let y = 0; y < 192; y++) for (let x = 0; x < 192; x++) {
        const q = bendPoint(x + 0.5, y + 0.5, bend, rig);
        if (q && inside(q)) out[y * 192 + x] = mask[Math.floor(q.y) * 192 + Math.floor(q.x)];
      }
      cache.set(bend, out);
    }
    return cache.get(bend);
  }
  function poseMasks(s, masks, rig) {
    return {...masks, ninja: warpedMask(masks.ninja, s.ninja.bend, rig)};
  }
  function transform(p) {
    const radians = (p.angle || 0) * Math.PI / 180, scale = p.scale ?? 1;
    const c = Math.cos(radians), s = Math.sin(radians);
    return {cx: p.x * STEP + 96, cy: p.y * STEP + 96, c, s, scale};
  }
  function local(t, x, y) {
    const dx = (x - t.cx) / t.scale, dy = (y - t.cy) / t.scale;
    return {x: 96 + t.c * dx + t.s * dy, y: 96 - t.s * dx + t.c * dy};
  }
  function world(t, x, y) {
    const dx = (x - 96) * t.scale, dy = (y - 96) * t.scale;
    return {x: t.cx + t.c * dx - t.s * dy, y: t.cy + t.s * dx + t.c * dy};
  }
  function inside(p) { return p.x >= 0 && p.y >= 0 && p.x < 192 && p.y < 192; }
  function sample(t, mask, x, y) {
    const dx = (x - t.cx) / t.scale, dy = (y - t.cy) / t.scale;
    return alphaAt(mask, 96 + t.c * dx + t.s * dy, 96 - t.s * dx + t.c * dy);
  }
  function contains(t, x, y) {
    const dx = (x - t.cx) / t.scale, dy = (y - t.cy) / t.scale;
    const u = t.c * dx + t.s * dy, v = -t.s * dx + t.c * dy;
    return u >= -96 && v >= -96 && u < 96 && v < 96;
  }
  function encloses(front, back) {
    const a = transform(front), b = transform(back);
    return [[0, 0], [0, 192], [192, 0], [192, 192]].every(([x, y]) => {
      const p = world(b, x, y), q = local(a, p.x, p.y);
      return Math.abs(q.x - 96) <= 96 + 1e-9 && Math.abs(q.y - 96) <= 96 + 1e-9;
    });
  }
  const maskTotals = new WeakMap();
  function legacyPose(s) {
    return Object.fromEntries(IDS.map(id => [id, {x: clamp(s[id].x), y: clamp(s[id].y), z: s[id].z}]));
  }
  function cutoutPose(s, affine) {
    if (!affine) return {...legacyPose(s), background: s.background, cover: s.cover};
    const n = clone(s);
    for (const id of IDS) {
      if (!n[id].angle) delete n[id].angle;
      if (!n[id].scale || n[id].scale === 1) delete n[id].scale;
    }
    if (!n.ninja.bend) delete n.ninja.bend;
    return n;
  }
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
    const p = local(transform(s[id]), x, y);
    return alphaAt(masks[id], p.x, p.y);
  }
  function maskArea(mask) {
    if (!maskTotals.has(mask)) {
      let total = 0;
      for (const a of mask) total += a / 255;
      maskTotals.set(mask, total);
    }
    return maskTotals.get(mask);
  }
  function fullyHidden(s, masks, id) {
    if (s.cover && s.cover !== "none") return s.cover === id || encloses(s[s.cover], s[id]);
    const top = front(s);
    return top !== id && maskArea(masks[top]) === 192 * 192 && encloses(s[top], s[id]);
  }
  function cutoutHit(s, masks, x, y, rig) {
    masks = poseMasks(s, masks, rig);
    if (x < 0 || y < 0 || x >= 512 || y >= 512) return null;
    if (s.cover && s.cover !== "none") {
      if (inside(local(transform(s[s.cover]), x, y))) return null;
    }
    const top = front(s);
    return [top, other(top)].find(id => !fullyHidden(s, masks, id) && pixelAlpha(s, masks, id, x, y) > 0) || null;
  }
  function cutoutVisibility(s, masks, id, rig) {
    masks = poseMasks(s, masks, rig);
    const t = transform(s[id]), top = front(s), above = other(id);
    const upper = transform(s[above]), shutter = s.cover && s.cover !== "none" ? transform(s[s.cover]) : null;
    if (fullyHidden(s, masks, id)) return 0;
    const total = maskArea(masks[id]) * t.scale ** 2;
    let visible = 0;
    const radius = 96 * t.scale * (Math.abs(t.c) + Math.abs(t.s));
    // Sample scene pixel centers so clipped parts and transformed occluders count.
    for (let y = Math.max(0, Math.floor(t.cy - radius)); y < Math.min(512, Math.ceil(t.cy + radius)); y++) {
      for (let x = Math.max(0, Math.floor(t.cx - radius)); x < Math.min(512, Math.ceil(t.cx + radius)); x++) {
        const a = sample(t, masks[id], x + 0.5, y + 0.5);
        if (!a || (shutter && contains(shutter, x + 0.5, y + 0.5))) continue;
        visible += a * (top === id ? 1 : 1 - sample(upper, masks[above], x + 0.5, y + 0.5));
      }
    }
    return total ? Math.min(1, visible / total) : 0;
  }
  const api = {bendPoint, bendValue, warpedMask, parseRig, encloses, alphaAt, pixelAlpha, cutoutHit, cutoutVisibility, transform, local, world, fine, legacyPose, cutoutPose, IDS, SIZE, MAX, STEP, DEFAULT, clone, clamp, other, overlap, front, visibility, bringFront, cover, reveal};
  if (typeof module !== "undefined" && module.exports) module.exports = api;
  if (!root.document) return;
  const $ = id => root.document.getElementById(id);
  const canvas = $("memory-canvas"), ctx = canvas.getContext("2d");
  const buttons = [...root.document.querySelectorAll("[data-object]")];
  let scene = {...clone(DEFAULT), background: "slate", cover: "none"}, selected = "ninja", undo = [], redo = [], drag = null;
  let images = null, cutouts = null, masks = null, capability = false, affine = false, arm = null, initialized = false, assetsReady = false, assetSeq = 0, revision = 0, nativeSeq = 0, nativeUrl = null, decoding = false;
  const codec = () => $("codec").value;
  const base = () => "/api/scene-lab/memory/" + codec() + "/";
  const isCutout = () => $("assembly").value === "cutout" && capability;
  const mode = () => isCutout() ? "cutout-" : $("assembly").value === "raw" ? "raw-" : "";
  const hasAffine = () => isCutout() && affine;
  const hasArm = () => hasAffine() && !!arm;
  const displayScene = () => hasAffine() ? (hasArm() ? scene : cutoutPose({...scene, ninja: {...scene.ninja, bend: 0}}, true))
    : isCutout() ? cutoutPose(scene, false) : legacyPose(scene);
  const payload = () => {
    if (!isCutout()) return legacyPose(scene);
    const p = cutoutPose(scene, affine);
    if (!hasArm()) delete p.ninja.bend;
    return p;
  };
  const currentVisibility = id => isCutout() && masks ? cutoutVisibility(displayScene(), masks, id, arm) : visibility(displayScene(), id);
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
    const shown = displayScene();
    ctx.clearRect(0, 0, 512, 512);
    if (images) {
      const active = isCutout() && cutouts ? cutouts : images;
      ctx.drawImage(isCutout() && cutouts ? cutouts[scene.background] : images.background, 0, 0, 512, 512);
      const top = front(shown);
      for (const id of [other(top), top]) {
        if (isCutout() && masks && fullyHidden(shown, masks, id)) continue;
        const image = id === "ninja" && hasArm() && shown.ninja.bend
          ? bentImage(active[id], shown.ninja.bend, arm) : active[id];
        drawPose(image, shown[id]);
      }
      if (isCutout() && cutouts && scene.cover !== "none") {
        drawPose(cutouts.shutter, shown[scene.cover]);
      }
    }
    const stored = $("stored-crop").getContext("2d");
    stored.clearRect(0, 0, 192, 192);
    if (images) stored.drawImage(isCutout() && cutouts ? cutouts[selected] : images[selected], 0, 0);
    $("source-frame").textContent = selected === "ninja" ? "IMG_6322 · 072" : "IMG_6321 · 044";
    const p = shown[selected], outline = $("memory-outline");
    outline.style.left = (p.x / 32 * 100) + "%";
    outline.style.top = (p.y / 32 * 100) + "%";
    outline.style.width = outline.style.height = (SIZE / 32 * 100) + "%";
    outline.style.transform = "rotate(" + (p.angle || 0) + "deg) scale(" + (p.scale ?? 1) + ")";
    for (const b of buttons) {
      b.setAttribute("aria-pressed", String(b.dataset.object === selected));
      const v = currentVisibility(b.dataset.object);
      b.textContent = name(b.dataset.object) + (v === 0 ? " · hidden" : "");
    }
    for (const axis of ["x", "y"]) {
      $(axis).step = hasAffine() ? String(1 / 64) : "1";
      $(axis).value = p[axis]; $(axis + "-value").textContent = p[axis];
    }
    $("grid-hint").textContent = hasAffine() ? "512 × 512 · ¼ px steps" : "512 × 512 · 16 px grid";
    $("transform-controls").hidden = !hasAffine();
    $("angle").value = p.angle || 0; $("angle-value").textContent = (p.angle || 0) + "°";
    $("scale").value = p.scale ?? 1; $("scale-value").textContent = Math.round((p.scale ?? 1) * 100) + "%";
    $("reset-transform").disabled = !(p.angle || (p.scale ?? 1) !== 1 || (selected === "ninja" && p.bend));
    $("arm-controls").hidden = !hasArm() || selected !== "ninja";
    $("bend").value = scene.ninja.bend || 0;
    $("bend-value").textContent = (scene.ninja.bend || 0) + "°";
    $("reset-bend").disabled = !scene.ninja.bend;
    const handle = $("palm-handle");
    const palm = hasArm() ? bendPoint(arm.palm.x, arm.palm.y, shown.ninja.bend || 0, arm, false) : null;
    const hp = palm ? world(transform(shown.ninja), palm.x, palm.y) : null;
    const visiblePoint = p => !!p && !!masks && cutoutHit(shown, masks, p.x, p.y, arm) === "ninja";
    const showLandmarks = hasArm() && selected === "ninja";
    handle.hidden = !showLandmarks || (!visiblePoint(hp) && !(drag && drag.kind === "bend"));
    $("arm-landmarks").hidden = !showLandmarks;
    $("arm-key").hidden = !showLandmarks;
    for (const marker of root.document.querySelectorAll("[data-landmark]")) {
      const k = marker.dataset.landmark;
      const p = showLandmarks ? world(transform(shown.ninja), arm[k].x, arm[k].y) : null;
      marker.hidden = !visiblePoint(p);
      if (p) {
        marker.style.left = p.x / 512 * 100 + "%";
        marker.style.top = p.y / 512 * 100 + "%";
      }
    }
    $("layout-badge").textContent = handle.hidden ? "Interactive" : "Drag ring to bend arm";
    if (hp) {
      handle.style.left = hp.x / 512 * 100 + "%";
      handle.style.top = hp.y / 512 * 100 + "%";
    }
    handle.classList.toggle("active", !!drag && drag.kind === "bend");
    $("position-hint").textContent = hasAffine()
      ? "Drag freely. Arrows move 1 pixel. Shift + arrows move ¼ pixel."
      : "This mode uses whole grid cells (16 pixels). Cutout transforms are retained when switching modes.";
    $("z-value").textContent = p.z === 2 ? "Front" : "Back";
    const v = currentVisibility(selected);
    $("visibility").textContent = name(selected) + " · " + (v === 0 ? "Fully occluded" : v === 1 ? "Fully visible" : Math.round(v * 100) + "% visible") + (images ? " · Memory retained" : "");
    $("undo").disabled = !undo.length; $("redo").disabled = !redo.length;
    $("front").disabled = front(scene) === selected;
    $("reveal").disabled = isCutout() ? scene.cover === "none" : overlap(shown.ninja, shown.box) === 0;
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
      ? "Object saves a 12 × 12 float32 code. The mask stays in Studio. Scene saves a portable .slm package with the background, visible codes and feature maps for replay. Fully hidden layers have zeroed slots."
      : "Save the original 12 × 12 observation, the 20 × 20 observation with context, or the current 32 × 32 scene as float32.";
    $("export-context").hidden = isCutout();
    $("export-title").textContent = isCutout() ? "Memory exports" : "Raw latent exports";
    $("native-hint").textContent = isCutout()
      ? "The first decode prepares the feature cache and may take longer. Native output can differ from the layout proxy."
      : "Decode the assembled latent grid to inspect the codec output.";
  }
  function drawPose(image, p) {
    const t = transform(p);
    ctx.save(); ctx.translate(t.cx, t.cy); ctx.rotate((p.angle || 0) * Math.PI / 180);
    ctx.scale(t.scale, t.scale); ctx.drawImage(image, -96, -96); ctx.restore();
  }
  const bentImages = new WeakMap();
  function bentImage(image, bend, rig) {
    let cache = bentImages.get(image);
    if (!cache) {
      const source = root.document.createElement("canvas"); source.width = source.height = 192;
      const c = source.getContext("2d", {willReadFrequently: true});
      c.drawImage(image, 0, 0);
      cache = {rgba: c.getImageData(0, 0, 192, 192).data, images: new Map()};
      bentImages.set(image, cache);
    }
    if (cache.images.has(bend)) return cache.images.get(bend);
    const out = root.document.createElement("canvas"); out.width = out.height = 192;
    const c = out.getContext("2d"), data = c.createImageData(192, 192);
    for (let y = 0; y < 192; y++) for (let x = 0; x < 192; x++) {
      const q = bendPoint(x + 0.5, y + 0.5, bend, rig);
      if (!q || !inside(q)) continue;
      const src = (Math.floor(q.y) * 192 + Math.floor(q.x)) * 4, dst = (y * 192 + x) * 4;
      for (let k = 0; k < 4; k++) data.data[dst + k] = cache.rgba[src + k];
    }
    c.putImageData(data, 0, 0);
    // Keep the most recent previews; the original image remains immutable.
    if (cache.images.size >= 12) cache.images.delete(cache.images.keys().next().value);
    cache.images.set(bend, out);
    return out;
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
    capability = affine = false; arm = null; render();
    $("layout-status").textContent = "Loading memories…";
    try {
      const response = await fetch(path + "background.png");
      if (!response.ok) throw failure(response);
      const available = response.headers.get("X-Scene-Cutout") === "1";
      const supportsAffine = response.headers.get("X-Scene-Affine") === "1";
      const supportsArm = response.headers.get("X-Scene-Arm") === "1"
        ? parseRig(response.headers.get("X-Scene-Arm-Rig")) : null;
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
          capability = true; affine = supportsAffine; arm = supportsArm;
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
      scene[selected][axis] = (hasAffine() ? fine : clamp)(Number($(axis).value)); invalidate(); render();
    });
    $(axis).addEventListener("change", () => {
      if (before && !equal(before, scene)) { undo.push(before); redo = []; }
      before = null; render();
    });
  }
  for (const key of ["angle", "scale"]) {
    let before = null;
    $(key).addEventListener("input", () => {
      if (!hasAffine()) return;
      if (!before) before = clone(scene);
      const value = Number($(key).value), fallback = key === "angle" ? 0 : 1;
      if (value === fallback) delete scene[selected][key];
      else scene[selected][key] = value;
      invalidate(); render();
    });
    $(key).addEventListener("change", () => {
      if (before && !equal(before, scene)) { undo.push(before); redo = []; }
      before = null; render();
    });
  }
  $("reset-transform").addEventListener("click", () => {
    const n = clone(scene); delete n[selected].angle; delete n[selected].scale;
    if (selected === "ninja") delete n.ninja.bend;
    record(n);
  });
  let beforeBend = null;
  function setBend(target, value) {
    const b = bendValue(value);
    if (b) target.ninja.bend = b; else delete target.ninja.bend;
  }
  $("bend").addEventListener("input", () => {
    if (!hasArm() || selected !== "ninja") return;
    if (!beforeBend) beforeBend = clone(scene);
    setBend(scene, Number($("bend").value)); invalidate(); render();
  });
  $("bend").addEventListener("change", () => {
    if (beforeBend && !equal(beforeBend, scene)) { undo.push(beforeBend); redo = []; }
    beforeBend = null; render();
  });
  $("reset-bend").addEventListener("click", () => {
    const n = clone(scene); delete n.ninja.bend; record(n);
  });
  function point(e) {
    const r = canvas.getBoundingClientRect();
    return {x: (e.clientX - r.left) * 32 / r.width, y: (e.clientY - r.top) * 32 / r.height};
  }
  function palmAngle(e) {
    const p = point(e), q = local(transform(scene.ninja), p.x * STEP, p.y * STEP);
    return Math.atan2(q.y - arm.elbow.y, arm.side * (q.x - arm.elbow.x)) * degrees;
  }
  const handle = $("palm-handle");
  handle.addEventListener("pointerdown", e => {
    if (e.button !== 0 || drag || !hasArm() || selected !== "ninja") return;
    e.preventDefault();
    drag = {kind: "bend", pointer: e.pointerId, angle: palmAngle(e), before: clone(scene)};
    handle.setPointerCapture(e.pointerId); handle.classList.add("active");
  });
  handle.addEventListener("pointermove", e => {
    if (!drag || drag.kind !== "bend" || drag.pointer !== e.pointerId) return;
    const delta = ((palmAngle(e) - drag.angle + 540) % 360) - 180;
    const b = bendValue((drag.before.ninja.bend || 0) + delta);
    if (b !== (scene.ninja.bend || 0)) { setBend(scene, b); invalidate(); render(); }
  });
  function endPalm(e, cancel) {
    if (!drag || drag.kind !== "bend" || drag.pointer !== e.pointerId) return;
    if (cancel) { scene = drag.before; invalidate(); }
    else if (!equal(drag.before, scene)) { undo.push(drag.before); redo = []; }
    drag = null; handle.classList.remove("active"); render();
  }
  handle.addEventListener("pointerup", e => endPalm(e, false));
  handle.addEventListener("pointercancel", e => endPalm(e, true));
  handle.addEventListener("lostpointercapture", e => endPalm(e, false));
  handle.addEventListener("keydown", e => {
    if (!hasArm() || selected !== "ninja" || !["ArrowLeft", "ArrowRight", "ArrowUp", "ArrowDown"].includes(e.key)) return;
    e.preventDefault(); const n = clone(scene);
    setBend(n, (n.ninja.bend || 0) + (["ArrowLeft", "ArrowUp"].includes(e.key) ? -1 : 1));
    record(n);
  });
  function hit(p, id) {
    const a = displayScene()[id]; return p.x >= a.x && p.y >= a.y && p.x < a.x + SIZE && p.y < a.y + SIZE;
  }
  canvas.addEventListener("pointerdown", e => {
    if (e.button !== 0 || drag) return;
    const p = point(e), top = front(scene);
    const id = isCutout() && masks ? cutoutHit(displayScene(), masks, p.x * STEP, p.y * STEP, arm)
      : hit(p, top) ? top : hit(p, other(top)) ? other(top) : null;
    if (!id) return;
    choose(id); drag = {id, pointer: e.pointerId, p, before: clone(scene)};
    canvas.setPointerCapture(e.pointerId); canvas.classList.add("dragging");
  });
  canvas.addEventListener("pointermove", e => {
    if (!drag || drag.kind === "bend" || drag.pointer !== e.pointerId) return;
    const p = point(e), old = drag.before[drag.id];
    const snap = hasAffine() ? fine : clamp;
    const origin = hasAffine() ? old : {x: clamp(old.x), y: clamp(old.y)};
    const x = snap(origin.x + p.x - drag.p.x), y = snap(origin.y + p.y - drag.p.y);
    if (scene[drag.id].x !== x || scene[drag.id].y !== y) {
      scene[drag.id].x = x; scene[drag.id].y = y; invalidate(); render();
    }
  });
  function endDrag(e, cancel) {
    if (!drag || drag.kind === "bend" || drag.pointer !== e.pointerId) return;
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
    const start = hasAffine() ? n[selected][axis] : clamp(n[selected][axis]);
    n[selected][axis] = hasAffine() ? fine(start + d * (e.shiftKey ? 1 / 64 : 1 / 16)) : clamp(start + d);
    record(n);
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
