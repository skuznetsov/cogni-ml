(function attachStudioHairMatting(root) {
  "use strict";

  const DEFAULT_RADIUS = 4;
  const MIN_RADIUS = 1;
  const MAX_RADIUS = 12;
  const MAX_PIXELS = 16_777_216;
  const MAX_SIDE = 4096;
  const SAMPLE_LIMIT = 9;

  function validate({ rgba, width, height, contourMask, radius }) {
    if (!Number.isSafeInteger(width) || width < 1 || width > MAX_SIDE || !Number.isSafeInteger(height) || height < 1 || height > MAX_SIDE) {
      throw new RangeError(`Image width and height must be positive safe integers no larger than ${MAX_SIDE}.`);
    }
    const pixelCount = width * height;
    if (!Number.isSafeInteger(pixelCount) || pixelCount > MAX_PIXELS) {
      throw new RangeError("Image dimensions are too large to matte.");
    }
    if (rgba == null || rgba.length !== pixelCount * 4) {
      throw new TypeError("RGBA data length must equal width × height × 4.");
    }
    if (contourMask == null || contourMask.length !== pixelCount) {
      throw new TypeError("Contour mask length must equal width × height.");
    }
    const effectiveRadius = radius == null ? DEFAULT_RADIUS : radius;
    if (!Number.isSafeInteger(effectiveRadius) || effectiveRadius < MIN_RADIUS || effectiveRadius > MAX_RADIUS) {
      throw new RangeError(`Radius must be an integer from ${MIN_RADIUS} to ${MAX_RADIUS} source pixels.`);
    }
    return { pixelCount, radius: effectiveRadius };
  }

  function buildCoreClasses(mask, width, height) {
    const core = new Uint8Array(width * height);
    if (width < 3 || height < 3) return core;

    // Keep only confident color samples at least one pixel inside a uniform
    // mask class. Three rolling rows avoid another image-sized scratch plane.
    const rows = [new Uint8Array(width), new Uint8Array(width), new Uint8Array(width)];
    function fillHorizontalClasses(y, output) {
      output.fill(0);
      const row = y * width;
      for (let x = 1; x < width - 1; x += 1) {
        const a = mask[row + x - 1];
        const b = mask[row + x];
        const c = mask[row + x + 1];
        if (a === 255 && b === 255 && c === 255) output[x] = 1;
        else if (a === 0 && b === 0 && c === 0) output[x] = 2;
      }
    }

    fillHorizontalClasses(0, rows[0]);
    fillHorizontalClasses(1, rows[1]);
    fillHorizontalClasses(2, rows[2]);
    for (let y = 1; y < height - 1; y += 1) {
      const row = y * width;
      const previous = rows[0];
      const current = rows[1];
      const next = rows[2];
      for (let x = 1; x < width - 1; x += 1) {
        const label = current[x];
        if (label !== 0 && previous[x] === label && next[x] === label) core[row + x] = label;
      }
      if (y + 2 < height) {
        rows[0].set(rows[1]);
        rows[1].set(rows[2]);
        fillHorizontalClasses(y + 2, rows[2]);
      }
    }
    return core;
  }

  function buildOutsideBand(mask, width, height, radius) {
    const count = width * height;
    const horizontal = new Uint8Array(count);
    const band = new Uint8Array(count);

    for (let y = 0; y < height; y += 1) {
      const row = y * width;
      let covered = 0;
      for (let x = 0; x <= Math.min(width - 1, radius); x += 1) {
        if (mask[row + x] > 0) covered += 1;
      }
      for (let x = 0; x < width; x += 1) {
        const left = Math.max(0, x - radius);
        const right = Math.min(width - 1, x + radius);
        horizontal[row + x] = covered > 0 ? 1 : 0;
        const nextLeft = Math.max(0, x + 1 - radius);
        const nextRight = Math.min(width - 1, x + 1 + radius);
        if (nextLeft > left && mask[row + left] > 0) covered -= 1;
        if (nextRight > right && mask[row + nextRight] > 0) covered += 1;
      }
    }

    for (let x = 0; x < width; x += 1) {
      let top = 0;
      let bottom = Math.min(height - 1, radius);
      let coveredRows = 0;
      for (let y = top; y <= bottom; y += 1) coveredRows += horizontal[y * width + x];
      for (let y = 0; y < height; y += 1) {
        const index = y * width + x;
        if (coveredRows > 0 && mask[index] === 0) band[index] = 1;
        const nextTop = Math.max(0, y + 1 - radius);
        const nextBottom = Math.min(height - 1, y + 1 + radius);
        if (nextTop > top) {
          coveredRows -= horizontal[top * width + x];
          top = nextTop;
        }
        if (nextBottom > bottom) {
          coveredRows += horizontal[nextBottom * width + x];
          bottom = nextBottom;
        }
      }
    }
    return band;
  }

  function addNearest(indices, distances, count, index, distance, limit) {
    if (count >= limit && distance >= distances[limit - 1]) return count;
    let position = count < limit ? count : limit - 1;
    while (position > 0 && distance < distances[position - 1]) {
      if (position < limit) {
        distances[position] = distances[position - 1];
        indices[position] = indices[position - 1];
      }
      position -= 1;
    }
    distances[position] = distance;
    indices[position] = index;
    return Math.min(limit, count + 1);
  }

  function median(samples, count, rgba, channel, scratch) {
    for (let i = 0; i < count; i += 1) scratch[i] = rgba[samples[i] * 4 + channel];
    scratch.subarray(0, count).sort();
    const middle = count >> 1;
    return count & 1 ? scratch[middle] : (scratch[middle - 1] + scratch[middle]) * 0.5;
  }

  function nearestReference(samples, count, rgba, width, x, y, foreground) {
    let best = -1;
    let bestCost = Infinity;
    for (let i = 0; i < count; i += 1) {
      const index = samples[i];
      const dx = index % width - x;
      const dy = ((index - index % width) / width) - y;
      // Prefer a nearby fully selected cloth pixel whose source color is
      // representative of the local foreground endpoint.
      const r = rgba[index * 4] - foreground[0];
      const g = rgba[index * 4 + 1] - foreground[1];
      const b = rgba[index * 4 + 2] - foreground[2];
      const cost = dx * dx + dy * dy + 0.32 * (r * r + g * g + b * b);
      if (cost < bestCost) {
        bestCost = cost;
        best = index;
      }
    }
    return best;
  }

  function matteHairOverGarment(options) {
    if (!options || typeof options !== "object") throw new TypeError("Matting options are required.");
    const { rgba, width, height, contourMask } = options;
    const { pixelCount, radius } = validate({ rgba, width, height, contourMask, radius: options.radius });
    const alpha = new Uint8Array(contourMask);
    const references = new Int32Array(pixelCount);
    references.fill(-1);
    const core = buildCoreClasses(contourMask, width, height);
    const band = buildOutsideBand(contourMask, width, height, radius);
    const sampleReach = Math.min(14, radius + 4);
    const fgIndices = new Int32Array(SAMPLE_LIMIT);
    const bgIndices = new Int32Array(SAMPLE_LIMIT);
    const fgDistances = new Float32Array(SAMPLE_LIMIT);
    const bgDistances = new Float32Array(SAMPLE_LIMIT);
    const channelScratch = new Float32Array(SAMPLE_LIMIT);
    const foreground = new Float32Array(3);
    const background = new Float32Array(3);
    const minimumColorSeparation = 20;
    const minimumAlpha = 0.08;
    const fitTolerance = 0.25;

    for (let y = 0; y < height; y += 1) {
      const row = y * width;
      for (let x = 0; x < width; x += 1) {
        const index = row + x;
        if (!band[index] || rgba[index * 4 + 3] !== 255) continue;
        let fgCount = 0;
        let bgCount = 0;
        const startY = Math.max(0, y - sampleReach);
        const endY = Math.min(height - 1, y + sampleReach);
        const startX = Math.max(0, x - sampleReach);
        const endX = Math.min(width - 1, x + sampleReach);
        for (let sampleY = startY; sampleY <= endY; sampleY += 1) {
          const sampleRow = sampleY * width;
          const dy = sampleY - y;
          for (let sampleX = startX; sampleX <= endX; sampleX += 1) {
            const sampleIndex = sampleRow + sampleX;
            const label = core[sampleIndex];
            if (!label || rgba[sampleIndex * 4 + 3] !== 255) continue;
            const dx = sampleX - x;
            const distance = dx * dx + dy * dy;
            if (label === 1) fgCount = addNearest(fgIndices, fgDistances, fgCount, sampleIndex, distance, SAMPLE_LIMIT);
            else bgCount = addNearest(bgIndices, bgDistances, bgCount, sampleIndex, distance, SAMPLE_LIMIT);
          }
        }
        if (fgCount < 3 || bgCount < 3) continue;

        for (let channel = 0; channel < 3; channel += 1) {
          foreground[channel] = median(fgIndices, fgCount, rgba, channel, channelScratch);
          background[channel] = median(bgIndices, bgCount, rgba, channel, channelScratch);
        }
        const dr = foreground[0] - background[0];
        const dg = foreground[1] - background[1];
        const db = foreground[2] - background[2];
        const separationSquared = dr * dr + dg * dg + db * db;
        if (separationSquared < minimumColorSeparation * minimumColorSeparation) continue;

        const colorOffset = index * 4;
        const ir = rgba[colorOffset] - background[0];
        const ig = rgba[colorOffset + 1] - background[1];
        const ib = rgba[colorOffset + 2] - background[2];
        const estimatedAlpha = (ir * dr + ig * dg + ib * db) / separationSquared;
        if (estimatedAlpha < minimumAlpha || estimatedAlpha > 1.2) continue;
        const fittedAlpha = Math.max(0, Math.min(1, estimatedAlpha));
        const errorR = ir - fittedAlpha * dr;
        const errorG = ig - fittedAlpha * dg;
        const errorB = ib - fittedAlpha * db;
        const residual = Math.sqrt(errorR * errorR + errorG * errorG + errorB * errorB);
        const colorDistance = Math.sqrt(separationSquared);
        if (residual > Math.max(18, colorDistance * fitTolerance)) continue;

        const reference = nearestReference(fgIndices, fgCount, rgba, width, x, y, foreground);
        if (reference < 0 || contourMask[reference] !== 255 || rgba[reference * 4 + 3] !== 255) continue;
        // New contour pixels always use an explicit fractional transfer entry;
        // opaque input-mask pixels remain the only 255-coverage entries.
        const coverage = Math.max(1, Math.min(254, Math.round(fittedAlpha * 255)));
        alpha[index] = coverage;
        references[index] = reference;
      }
    }

    return { alpha, references };
  }

  const api = Object.freeze({ matteHairOverGarment });
  root.StudioHairMatting = api;
  if (typeof module === "object" && module && module.exports) module.exports = api;
})(globalThis);
