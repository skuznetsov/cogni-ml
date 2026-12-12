"use strict";

const assert = require("node:assert/strict");
const { matteHairOverGarment } = require("./hair_matting.js");

function setPixel(rgba, width, x, y, color) {
  rgba.set([color[0], color[1], color[2], 255], (y * width + x) * 4);
}

function createHairBoundary() {
  const width = 56;
  const height = 32;
  const rgba = new Uint8ClampedArray(width * height * 4);
  const contourMask = new Uint8Array(width * height);
  const cloth = [180, 35, 25];
  const hair = [60, 44, 28];
  const half = [120, 39, 26];
  for (let y = 0; y < height; y += 1) {
    for (let x = 0; x < width; x += 1) {
      const color = x < 22 ? cloth : x === 22 ? half : hair;
      setPixel(rgba, width, x, y, color);
      if (x < 22) contourMask[y * width + x] = 255;
    }
  }
  return { rgba, contourMask, width, height };
}

{
  const { rgba, contourMask, width, height } = createHairBoundary();
  const originalRgba = new Uint8ClampedArray(rgba);
  const originalMask = new Uint8Array(contourMask);
  const result = matteHairOverGarment({ rgba, width, height, contourMask });
  const at = (x, y) => y * width + x;
  assert.ok(result.alpha[at(22, 12)] >= 110 && result.alpha[at(22, 12)] <= 150, "the mixed hair/cloth edge should get fractional coverage");
  assert.equal(result.alpha[at(23, 12)], 0, "pure hair should remain outside the garment matte");
  assert.equal(result.alpha[at(10, 12)], 255, "the original garment interior should remain opaque");
  assert.equal(result.references[at(22, 12)] >= 0, true, "fractional edge coverage should name a source-cloth reference");
  const reference = result.references[at(22, 12)];
  assert.equal(contourMask[reference], 255, "references must point to fully selected source cloth");
  assert.equal(rgba[reference * 4 + 3], 255, "references must point to fully opaque source pixels");
  assert.ok(result.alpha[at(22, 12)] < 255, "new matte coverage must stay fractional for explicit transfer");
  assert.ok(Math.abs(reference % width - 22) <= 32 && Math.abs(Math.floor(reference / width) - 12) <= 32, "reference coordinates must stay within the backend bound");
  assert.equal(result.references[at(23, 12)], -1, "unselected pixels must not receive a reference");
  assert.deepEqual(rgba, originalRgba, "source RGBA must not be mutated");
  assert.deepEqual(contourMask, originalMask, "contour mask must not be mutated");
}

{
  const { rgba, contourMask, width, height } = createHairBoundary();
  const candidate = 12 * width + 22;
  const reference = 12 * width + 20;
  rgba[candidate * 4 + 3] = 200;
  rgba[reference * 4 + 3] = 200;
  const result = matteHairOverGarment({ rgba, width, height, contourMask });
  assert.equal(result.alpha[candidate], 0, "translucent source pixels must not receive a guessed matte");
  assert.equal(result.references[candidate], -1, "non-opaque source pixels must never receive a reference");
}

{
  const width = 8;
  const height = 8;
  const rgba = new Uint8Array(width * height * 4);
  const mask = new Uint8Array(width * height);
  for (let i = 0; i < width * height; i += 1) rgba.set([120, 80, 60, 255], i * 4);
  mask.fill(127, 4 * width);
  const result = matteHairOverGarment({ rgba, width, height, contourMask: mask, radius: 2 });
  assert.deepEqual(result.alpha, mask, "ambiguous colors should preserve existing soft coverage without inventing an outside matte");
  assert.ok(Array.from(result.references).every(reference => reference === -1), "ambiguous colors should not acquire references");
}

assert.throws(() => matteHairOverGarment({ rgba: new Uint8Array(16), width: 2, height: 2, contourMask: new Uint8Array(4), radius: 0 }), RangeError);
console.log("hair_matting: mixed boundary, hair exclusion, reference safety, immutability, and validation passed");
