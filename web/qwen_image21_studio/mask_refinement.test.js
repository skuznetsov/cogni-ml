"use strict";

const assert = require("node:assert/strict");
const { refine, proposeFringe } = require("./mask_refinement.js");

function setPixel(rgba, width, x, y, color, alpha = 255) {
  const offset = (y * width + x) * 4;
  rgba[offset] = color[0];
  rgba[offset + 1] = color[1];
  rgba[offset + 2] = color[2];
  rgba[offset + 3] = alpha;
}

function createPortraitEdge() {
  const width = 64;
  const height = 48;
  const rgba = new Uint8ClampedArray(width * height * 4);
  const mask = new Uint8Array(width * height);
  for (let y = 0; y < height; y += 1) {
    for (let x = 0; x < width; x += 1) {
      let color = [225, 225, 220];
      if (y >= 20) {
        const darkKnit = (x + y) % 7 === 0;
        color = darkKnit ? [88, 27, 28] : [151, 39, 38];
      }
      if (y >= 10 && y <= 22 && x >= 6 && x < 24) color = [62, 40, 31];
      if (y >= 10 && y <= 22 && x >= 24 && x < 42) color = [194, 143, 123];
      setPixel(rgba, width, x, y, color);
      if (y >= 23) mask[y * width + x] = 255;
    }
  }
  return { rgba, mask, width, height };
}

{
  const { rgba, mask, width, height } = createPortraitEdge();
  // Transparent source pixels have no reliable RGB evidence and must not grow.
  setPixel(rgba, width, 51, 21, [151, 39, 38], 0);
  const originalRgba = new Uint8ClampedArray(rgba);
  const originalMask = new Uint8Array(mask);
  const result = refine(rgba, mask, width, height, 3);
  const at = (x, y) => result[y * width + x];

  assert.equal(at(50, 21), 255, "the connected red knit rim should be recovered");
  assert.equal(at(10, 21), 0, "brown hair should stay outside the mask");
  assert.equal(at(31, 21), 0, "skin should stay outside the mask");
  assert.equal(at(51, 21), 0, "transparent source pixels should not be inferred from RGB");
  assert.equal(at(50, 18), 0, "pixels beyond the requested radius should stay unchanged");
  assert.ok(Array.from(result).every(value => value === 0 || value === 255), "binary input should produce a binary mask");
  assert.deepEqual(rgba, originalRgba, "source RGBA must not be mutated");
  assert.deepEqual(mask, originalMask, "input mask must not be mutated");
}

{
  const width = 12;
  const height = 10;
  const rgba = new Uint8Array(width * height * 4);
  const mask = new Uint8Array(width * height);
  for (let i = 0; i < width * height; i += 1) {
    rgba.set([90, 80, 70, 255], i * 4);
    if (Math.floor(i / width) >= 5) mask[i] = 127;
  }
  const result = refine(rgba, mask, width, height, 2);
  assert.deepEqual(result, mask, "ambiguous colors should be rejected and soft coverage preserved");
}

assert.throws(() => refine(new Uint8Array(16), new Uint8Array(4), 2, 2, 0), RangeError);

{
  const { rgba, mask, width, height } = createPortraitEdge();
  const edited = new Uint8ClampedArray(rgba);
  for (let y = 23; y < height; y += 1) {
    for (let x = 43; x < width; x += 1) setPixel(edited, width, x, y, [23, 80, 98]);
  }
  setPixel(edited, width, 50, 20, [23, 80, 98]);
  mask[25 * width + 52] = 127;
  const originalMask = mask.slice();
  const at = (x, y) => y * width + x;
  const bounds = { x: 0, y: 0, width: 56, height };
  const proposal = proposeFringe({ rgba, edited, mask, width, height, radius: 4, bounds });

  assert.ok(proposal.count > 0);
  assert.equal(proposal.additions[at(50, 21)], 255, "include the unchanged knit beside the edit");
  assert.equal(proposal.additions[at(50, 20)], 0, "do not add an already recolored pixel");
  assert.equal(proposal.additions[at(57, 21)], 0, "do not add outside the edit window");
  assert.equal(proposal.additions[at(52, 25)], 0, "do not replace partial coverage");
  assert.equal(proposal.additions[at(15, 21)], 0, "do not add the nearby hair");
  assert.equal(proposal.additions[at(31, 21)], 0, "do not add nearby skin");
  assert.deepEqual(mask, originalMask, "preview must leave the mask untouched");
  assert.equal(proposeFringe({ rgba, edited: rgba, mask, width, height, radius: 4 }).count, 0,
    "a completed edit without a local color change cannot show a leftover fringe");
  assert.ok(proposeFringe({ rgba, mask, width, height, radius: 4 }).count > 0,
    "a painted or uploaded mask can be previewed before generation");
}

console.log("mask_refinement: contour and fringe preview checks passed");
