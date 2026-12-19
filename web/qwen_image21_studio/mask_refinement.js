(function attachMaskRefinement(root) {
  "use strict";

  const MIN_RADIUS = 1;
  const MAX_RADIUS = 12;

  function validateBuffers(rgba, mask, width, height, radius) {
    if (!Number.isSafeInteger(width) || width < 1 || !Number.isSafeInteger(height) || height < 1) {
      throw new RangeError("Image width and height must be positive safe integers.");
    }
    if (!Number.isSafeInteger(width * height) || width * height > 0x3fffffff) {
      throw new RangeError("Image dimensions are too large to refine.");
    }
    if (!Number.isSafeInteger(radius) || radius < MIN_RADIUS || radius > MAX_RADIUS) {
      throw new RangeError(`Radius must be an integer from ${MIN_RADIUS} to ${MAX_RADIUS} source pixels.`);
    }
    if (!rgba || rgba.length !== width * height * 4) {
      throw new TypeError("RGBA data length must equal width × height × 4.");
    }
    if (!mask || mask.length !== width * height) {
      throw new TypeError("Mask data length must equal width × height.");
    }
  }

  function median(values, length) {
    values.subarray(0, length).sort();
    const middle = length >> 1;
    return length & 1 ? values[middle] : (values[middle - 1] + values[middle]) * 0.5;
  }

  function colorFeature(r, g, b, channel) {
    const sum = Math.max(1, r + g + b);
    if (channel === 0) return r * 255 / sum;
    if (channel === 1) return g * 255 / sum;
    if (channel === 2) return b * 255 / sum;
    return (0.299 * r + 0.587 * g + 0.114 * b) * 0.16;
  }

  function colorDistance(r, g, b, luminance, center) {
    const red = r - center[0];
    const green = g - center[1];
    const blue = b - center[2];
    const light = luminance - center[3];
    return Math.sqrt(red * red + green * green + blue * blue + light * light);
  }

  function refine(rgba, mask, width, height, radius, eligible = null) {
    validateBuffers(rgba, mask, width, height, radius);

    const pixelCount = width * height;
    const labels = new Uint8Array(pixelCount);
    // Preserve pre-existing coverage everywhere the color evidence does not
    // justify a change. For the binary SAM mask this is still strictly 0/255.
    const output = new Uint8Array(mask);
    for (let i = 0; i < pixelCount; i += 1) {
      // Studio treats every nonzero coverage byte as selected.
      const selected = mask[i] > 0 ? 1 : 0;
      labels[i] = selected;
    }

    // Keep color references away from the uncertain one-pixel contour itself.
    const cores = new Uint8Array(pixelCount);
    for (let y = 1; y < height - 1; y += 1) {
      const row = y * width;
      for (let x = 1; x < width - 1; x += 1) {
        const index = row + x;
        const label = labels[index];
        let uniform = true;
        for (let dy = -1; dy <= 1 && uniform; dy += 1) {
          const neighborRow = index + dy * width;
          for (let dx = -1; dx <= 1; dx += 1) {
            if (labels[neighborRow + dx] !== label) {
              uniform = false;
              break;
            }
          }
        }
        if (uniform) cores[index] = label + 1;
      }
    }

    // Mark only pixels whose local square contains both mask classes. The
    // separable sliding windows avoid a radius-squared scan over the image.
    const horizontalForeground = new Uint8Array(pixelCount);
    const horizontalBackground = new Uint8Array(pixelCount);
    for (let y = 0; y < height; y += 1) {
      const row = y * width;
      let foregroundCount = 0;
      for (let x = 0; x <= Math.min(width - 1, radius); x += 1) foregroundCount += labels[row + x];
      for (let x = 0; x < width; x += 1) {
        const left = Math.max(0, x - radius);
        const right = Math.min(width - 1, x + radius);
        const windowWidth = right - left + 1;
        horizontalForeground[row + x] = foregroundCount > 0 ? 1 : 0;
        horizontalBackground[row + x] = foregroundCount < windowWidth ? 1 : 0;
        const nextLeft = Math.max(0, x + 1 - radius);
        const nextRight = Math.min(width - 1, x + 1 + radius);
        if (nextLeft > left) foregroundCount -= labels[row + left];
        if (nextRight > right) foregroundCount += labels[row + nextRight];
      }
    }

    const band = new Uint8Array(pixelCount);
    for (let x = 0; x < width; x += 1) {
      let top = 0;
      let bottom = Math.min(height - 1, radius);
      let foregroundRows = 0;
      let backgroundRows = 0;
      for (let y = top; y <= bottom; y += 1) {
        const index = y * width + x;
        foregroundRows += horizontalForeground[index];
        backgroundRows += horizontalBackground[index];
      }
      for (let y = 0; y < height; y += 1) {
        const index = y * width + x;
        if (foregroundRows > 0 && backgroundRows > 0) band[index] = 1;
        const nextTop = Math.max(0, y + 1 - radius);
        const nextBottom = Math.min(height - 1, y + 1 + radius);
        if (nextTop > top) {
          const leaving = top * width + x;
          foregroundRows -= horizontalForeground[leaving];
          backgroundRows -= horizontalBackground[leaving];
          top = nextTop;
        }
        if (nextBottom > bottom) {
          const entering = nextBottom * width + x;
          foregroundRows += horizontalForeground[entering];
          backgroundRows += horizontalBackground[entering];
          bottom = nextBottom;
        }
      }
    }

    // Sample a bounded neighborhood of eroded foreground/background pixels.
    // A small grid keeps the synchronous browser pass practical at large sizes.
    const sampleReach = Math.min(8, Math.max(3, radius + 2));
    const sampleStep = sampleReach >= 6 ? 2 : 1;
    const maxSamples = Math.ceil((sampleReach * 2 + 1) / sampleStep) ** 2;
    const featureSamples = Array.from({ length: 2 }, () => Array.from({ length: 4 }, () => new Uint8Array(maxSamples)));
    const centers = [new Float32Array(4), new Float32Array(4)];
    const minimumGain = 6;

    for (let y = 0; y < height; y += 1) {
      const row = y * width;
      for (let x = 0; x < width; x += 1) {
        const index = row + x;
        if (!band[index]) continue;
        // This conservative pass only recovers likely foreground pixels. It
        // never trims existing coverage; similar-looking hair can still be an
        // uncertain match, so review the overlay when fine strands touch cloth.
        if (labels[index] || (eligible && !eligible(x, y))) continue;
        const colorIndex = index * 4;
        if (rgba[colorIndex + 3] < 32) continue;

        let counts0 = 0;
        let counts1 = 0;
        const startY = Math.max(0, y - sampleReach);
        const endY = Math.min(height - 1, y + sampleReach);
        const startX = Math.max(0, x - sampleReach);
        const endX = Math.min(width - 1, x + sampleReach);
        for (let sy = startY; sy <= endY; sy += sampleStep) {
          const sampleRow = sy * width;
          for (let sx = startX; sx <= endX; sx += sampleStep) {
            const sampleIndex = sampleRow + sx;
            const core = cores[sampleIndex];
            if (!core || rgba[sampleIndex * 4 + 3] < 32) continue;
            const sampleClass = core - 1;
            const sampleCount = sampleClass ? counts1 : counts0;
            const red = rgba[sampleIndex * 4];
            const green = rgba[sampleIndex * 4 + 1];
            const blue = rgba[sampleIndex * 4 + 2];
            for (let channel = 0; channel < 4; channel += 1) {
              featureSamples[sampleClass][channel][sampleCount] = colorFeature(red, green, blue, channel);
            }
            if (sampleClass) counts1 += 1;
            else counts0 += 1;
          }
        }
        if (counts0 < 3 || counts1 < 3) continue;

        for (let channel = 0; channel < 4; channel += 1) {
          centers[0][channel] = median(featureSamples[0][channel], counts0);
          centers[1][channel] = median(featureSamples[1][channel], counts1);
        }
        const red = rgba[colorIndex];
        const green = rgba[colorIndex + 1];
        const blue = rgba[colorIndex + 2];
        const featureRed = colorFeature(red, green, blue, 0);
        const featureGreen = colorFeature(red, green, blue, 1);
        const featureBlue = colorFeature(red, green, blue, 2);
        const featureLuminance = colorFeature(red, green, blue, 3);
        const backgroundDistance = colorDistance(featureRed, featureGreen, featureBlue, featureLuminance, centers[0]);
        const foregroundDistance = colorDistance(featureRed, featureGreen, featureBlue, featureLuminance, centers[1]);
        if (backgroundDistance - foregroundDistance >= minimumGain && foregroundDistance + 2 <= backgroundDistance * 0.86) {
          // Reuse the band buffer: 2 means a color-qualified add candidate.
          band[index] = 2;
        }
      }
    }

    // Retain only candidates connected to the original mask. The queue carries
    // indices of eligible additions, never arbitrary newly classified islands.
    const queue = [];
    for (let y = 0; y < height; y += 1) {
      const row = y * width;
      for (let x = 0; x < width; x += 1) {
        const index = row + x;
        if (band[index] !== 2) continue;
        let touchesMask = false;
        for (let dy = -1; dy <= 1 && !touchesMask; dy += 1) {
          const ny = y + dy;
          if (ny < 0 || ny >= height) continue;
          for (let dx = -1; dx <= 1; dx += 1) {
            const nx = x + dx;
            if (nx >= 0 && nx < width && labels[ny * width + nx]) {
              touchesMask = true;
              break;
            }
          }
        }
        if (touchesMask) {
          band[index] = 3;
          queue.push(index);
        }
      }
    }
    for (let cursor = 0; cursor < queue.length; cursor += 1) {
      const index = queue[cursor];
      const x = index % width;
      const y = (index - x) / width;
      for (let dy = -1; dy <= 1; dy += 1) {
        const ny = y + dy;
        if (ny < 0 || ny >= height) continue;
        for (let dx = -1; dx <= 1; dx += 1) {
          const nx = x + dx;
          if (nx < 0 || nx >= width) continue;
          const neighbor = ny * width + nx;
          if (band[neighbor] === 2) {
            band[neighbor] = 3;
            queue.push(neighbor);
          }
        }
      }
    }
    for (let i = 0; i < pixelCount; i += 1) if (band[i] === 3) output[i] = 255;

    return output;
  }

  function proposeFringe({ rgba, edited = null, mask, width, height, radius, bounds = null }) {
    if (edited && edited.length !== rgba.length) {
      throw new TypeError("Input and result RGBA data must have the same length.");
    }
    const left = bounds?.x ?? 0;
    const top = bounds?.y ?? 0;
    const right = bounds ? left + bounds.width : width;
    const bottom = bounds ? top + bounds.height : height;

    function eligible(x, y) {
      if (x < left || x >= right || y < top || y >= bottom) return false;
      if (!edited) return true;
      const candidate = (y * width + x) * 4;
      for (let channel = 0; channel < 4; channel += 1) {
        if (Math.abs(rgba[candidate + channel] - edited[candidate + channel]) > 8) return false;
      }
      // The old garment color must lie next to an actual local edit.
      for (let sy = Math.max(top, y - radius); sy < Math.min(bottom, y + radius + 1); sy += 1) {
        for (let sx = Math.max(left, x - radius); sx < Math.min(right, x + radius + 1); sx += 1) {
          const sample = sy * width + sx;
          if (!mask[sample]) continue;
          const p = sample * 4;
          if (rgba[p + 3] < 32 || edited[p + 3] < 32) continue;
          if (Math.abs(rgba[p] - edited[p]) >= 24 ||
              Math.abs(rgba[p + 1] - edited[p + 1]) >= 24 ||
              Math.abs(rgba[p + 2] - edited[p + 2]) >= 24) return true;
        }
      }
      return false;
    }

    const additions = refine(rgba, mask, width, height, radius, eligible);
    let count = 0;
    for (let i = 0; i < additions.length; i += 1) {
      if (mask[i]) additions[i] = 0;
      if (additions[i]) count += 1;
    }
    return { additions, count };
  }

  // A soft cast shadow can cross a tight object mask. Offer a wider transition
  // on a neutral backdrop, without modifying the selection until acceptance.
  function proposeSurroundings({ rgba, mask, width, height, bounds = null }) {
    validateBuffers(rgba, mask, width, height, 1);
    const { x: left, y: top, width: w, height: h } = bounds ?? { x: 0, y: 0, width, height };
    const right = left + w, bottom = top + h;
    if (![left, top, w, h].every(Number.isSafeInteger) || left < 0 || top < 0 ||
        w < 1 || h < 1 || right > width || bottom > height) {
      throw new RangeError("Surroundings preview must fit within the image.");
    }
    const additions = new Uint8Array(width * height);
    const queue = new Uint32Array(w * h);
    const wall = new Uint8Array(width * height);
    let end = 0;
    function visitWall(i, previous) {
      if (wall[i] || mask[i] === 255) return;
      const p = i * 4;
      const lo = Math.min(rgba[p], rgba[p + 1], rgba[p + 2]);
      const hi = Math.max(rgba[p], rgba[p + 1], rgba[p + 2]);
      // A feathered strand can tint the wall inside an existing selection.
      const chromaLimit = Math.max(24, hi * (mask[i] ? 0.30 : 0.20));
      if (rgba[p + 3] !== 255 || lo < 36 || hi - lo > chromaLimit ||
          Math.abs(rgba[p + 1] - rgba[previous * 4 + 1]) > 55) return;
      wall[i] = 1;
      queue[end++] = i;
    }
    function neighbors(i, visit) {
      const x = i % width;
      if (x > left) visit(i - 1, i);
      if (x + 1 < right) visit(i + 1, i);
      if (i >= (top + 1) * width) visit(i - width, i);
      if (i < (bottom - 1) * width) visit(i + width, i);
    }
    // First find the exterior. Do not fill holes such as the space inside
    // a handle or an explicitly excluded patch enclosed by the selection.
    for (let y = top; y < bottom; y++) {
      const a = y * width + left, b = y * width + right - 1;
      visitWall(a, a);
      visitWall(b, b);
    }
    for (let x = left; x < right; x++) {
      const a = top * width + x, b = (bottom - 1) * width + x;
      visitWall(a, a);
      visitWall(b, b);
    }
    for (let i = 0; i < end; i++) neighbors(queue[i], visitWall);

    // Grow only from fully selected pixels. Cover stray fine strands before
    // tapering into the original wall, including across an old feathered rim.
    end = 0;
    function enqueue(i) {
      if (!wall[i]) return;
      wall[i] = 0;
      queue[end++] = i;
    }
    let seeds = 0;
    for (let y = top; y < bottom; y++) {
      for (let i = y * width + left; i < y * width + right; i++) {
        if (mask[i] === 255 && rgba[i * 4 + 3] === 255) {
          seeds++;
          neighbors(i, enqueue);
        }
      }
    }
    const radius = Math.max(4, Math.min(128, Math.round(Math.min(width, height) / 6),
      Math.round(Math.sqrt(seeds) * 0.5)));
    const core = Math.round(radius * 0.4);
    let first = 0, count = 0;
    for (let d = 1; d < radius && first < end; d++) {
      const t = Math.max(0, (d - core) / (radius - core));
      const coverage = Math.round(255 * (1 - t * t * (3 - 2 * t)));
      const stop = end;
      while (first < stop) {
        const i = queue[first++];
        let value = coverage;
        if (bounds) {
          // A crop boundary must not become a second hard seam.
          const x = i % width, y = (i - x) / width;
          const inset = Math.min(left > 0 ? x - left : radius, right < width ? right - 1 - x : radius,
            top > 0 ? y - top : radius, bottom < height ? bottom - 1 - y : radius);
          const u = Math.min(1, inset / (radius - core));
          value = Math.round(coverage * u * u * (3 - 2 * u));
        }
        if (value > mask[i]) {
          additions[i] = value;
          count++;
        }
        neighbors(i, enqueue);
      }
    }
    if (!count) return { additions, count };

    // A nearby object can truncate the long fade. Limit new coverage near
    // connected exclusions, leaving isolated specks and the old mask alone.
    // Reuse the wall map for a capped two-pass distance transform.
    const fade = 6;
    const excluded = (i) => !mask[i] && !additions[i];
    for (let y = top; y < bottom; y++) {
      for (let x = left, i = y * width + left; x < right; x++, i++) {
        const barrier = excluded(i) && ((x > left && excluded(i - 1)) ||
          (x + 1 < right && excluded(i + 1)) || (y > top && excluded(i - width)) ||
          (y + 1 < bottom && excluded(i + width)));
        wall[i] = barrier ? 0 : Math.min(x > left ? wall[i - 1] + 1 : fade,
          y > top ? wall[i - width] + 1 : fade, fade);
      }
    }
    for (let y = bottom - 1; y >= top; y--) {
      for (let x = right - 1, i = y * width + x; x >= left; x--, i--) {
        wall[i] = Math.min(wall[i], x + 1 < right ? wall[i + 1] + 1 : fade,
          y + 1 < bottom ? wall[i + width] + 1 : fade);
        if (!additions[i] || wall[i] === fade) continue;
        const u = wall[i] / fade;
        const cap = Math.round(255 * u * u * (3 - 2 * u));
        if (cap <= mask[i]) {
          additions[i] = 0;
          count--;
        } else {
          additions[i] = Math.min(additions[i], cap);
        }
      }
    }
    return { additions, count };
  }

  const api = Object.freeze({ refine, proposeFringe, proposeSurroundings });
  root.StudioMaskRefinement = api;
  if (typeof module === "object" && module && module.exports) module.exports = api;
})(globalThis);
