"use strict";

const assert = require("node:assert/strict");
const { proposeSurroundings } = require("./mask_refinement.js");

function portrait() {
  const width = 256;
  const height = 256;
  const rgba = new Uint8ClampedArray(width * height * 4);
  const mask = new Uint8Array(width * height);
  for (let y = 0; y < height; y += 1) {
    for (let x = 0; x < width; x += 1) {
      const i = y * width + x;
      // An opaque head beside a neutral wall with a soft shadow fading outward.
      const head = x >= 80 && x < 176 && y >= 48 && y < 208;
      const distance = Math.max(80 - x, x - 175, 0);
      const gray = Math.min(220, 110 + distance * 4);
      rgba.set(head ? [72, 48, 37, 255] : [gray, gray, gray, 255], i * 4);
      if (head) mask[i] = 255;
    }
  }
  return { rgba, mask, width, height };
}

{
  const input = portrait();
  const originalRgba = input.rgba.slice();
  const originalMask = input.mask.slice();
  const { additions, count } = proposeSurroundings(input);
  assert.ok(additions instanceof Uint8Array);
  assert.equal(additions.length, input.mask.length);
  assert.equal(count, additions.reduce((n, value) => n + Number(value > 0), 0));
  assert.ok(count > 0, "a neutral wall beside the head should receive a proposal");
  assert.ok(additions.some(value => value > 0 && value < 255), "the transition should include soft coverage");
  const edge = [];
  for (let x = 79; x >= 0; x -= 1) edge.push(additions[128 * input.width + x]);
  assert.ok(edge[0] > 0, "the wall immediately beside the head should be included");
  assert.ok(edge[0] > edge[edge.length - 1], "coverage should taper toward the far wall");
  assert.equal(edge[edge.length - 1], 0, "far wall should remain unchanged");
  assert.ok(edge.slice(0, edge.findIndex(value => value === 0)).every(value => value > 0),
    "the transition should be contiguous");
  assert.ok(additions.every((value, i) => !input.mask[i] || value === 0),
    "existing coverage must not be returned as an addition");
  assert.deepEqual(input.rgba, originalRgba);
  assert.deepEqual(input.mask, originalMask);
}

{
  const input = portrait();
  // Barriers immediately outside the left edge must block unreliable evidence.
  for (let y = 80; y < 176; y += 1) {
    const i = y * input.width + 79;
    input.rgba.set(y < 128 ? [240, 20, 20, 255] : [130, 130, 130, 0], i * 4);
  }
  const { additions } = proposeSurroundings(input);
  for (let y = 80; y < 176; y += 1) {
    assert.equal(additions[y * input.width + 79], 0, "saturated and transparent pixels are barriers");
  }
}

{
  const input = portrait();
  const bounds = { x: 68, y: 96, width: 16, height: 64 };
  const { additions, count } = proposeSurroundings({ ...input, bounds });
  assert.ok(count > 0, "the bounded wall edge should still be eligible");
  for (let i = 0; i < additions.length; i += 1) {
    const x = i % input.width;
    const y = Math.floor(i / input.width);
    if (x < bounds.x || x >= bounds.x + bounds.width || y < bounds.y || y >= bounds.y + bounds.height) {
      assert.equal(additions[i], 0, "proposals must stay inside bounds");
    }
  }
}

{
  const input = portrait();
  input.mask.fill(0);
  const { additions, count } = proposeSurroundings(input);
  assert.equal(count, 0);
  assert.ok(additions.every(value => value === 0), "an empty mask has no edge to extend");
  assert.throws(() => proposeSurroundings({ ...input, width: 0 }), RangeError);
  assert.throws(() => proposeSurroundings({ ...input, rgba: new Uint8Array(3) }), TypeError);
  assert.throws(() => proposeSurroundings({ ...input, mask: new Uint8Array(3) }), TypeError);
}

{
  const input = portrait();
  const at = (x, y) => y * input.width + x;
  // The old feather crosses a neutral wall with a thin stray strand.
  for (let x = 74; x <= 79; x++) input.mask[at(x, 128)] = (x - 73) * 40;
  input.rgba.set([147, 126, 116, 255], at(75, 128) * 4);
  input.rgba.set([147, 126, 116, 255], at(75, 129) * 4);
  input.rgba.set([155, 137, 125, 255], at(72, 128) * 4);
  input.mask[at(100, 128)] = 0;
  input.rgba.set([125, 125, 125, 255], at(100, 128) * 4);
  const { additions } = proposeSurroundings(input);
  assert.equal(additions[at(100, 128)], 0, "preserve a deliberately excluded hole");
  assert.equal(additions[at(72, 128)], 255, "avoid a floating strand just beyond the old rim");
  assert.equal(additions[at(76, 128)], 255, "replace the old ramp on the neutral wall");
  assert.equal(additions[at(75, 128)], 255, "cover tinted strand fragments in the old feather");
  assert.equal(additions[at(75, 129)], 0, "keep the stricter color limit outside the selection");
  const cover = (x) => Math.max(input.mask[at(x, 128)], additions[at(x, 128)]);
  // Measure the artificial edge when source and candidate shadows differ by 60 levels.
  let largestJump = 0;
  for (let x = 1; x <= 80; x++) {
    largestJump = Math.max(largestJump, Math.abs(cover(x) - cover(x - 1)) * 60 / 255);
  }
  assert.ok(largestJump < 5, "a single sharp shadow step must not move to the new perimeter");
  const bounds = { x: 54, y: 72, width: 70, height: 120 };
  const cropped = proposeSurroundings({ ...input, bounds });
  assert.equal(cropped.additions[at(bounds.x, 128)], 0, "fade out before the edge of a cropped edit");
  assert.throws(() => proposeSurroundings({ ...input, bounds: { ...bounds, x: -1 } }), RangeError);
}

{
  const input = portrait();
  input.mask.fill(0);
  input.mask[128 * input.width + 16] = 255;
  assert.ok(proposeSurroundings(input).count < 100, "a brush dot must not select a large wall");
}

{
  const input = portrait();
  // The edge of a bright garment must not cut a staircase into the new shadow.
  const at = (x, y) => y * input.width + x;
  for (let y = 100; y < 150; y++) {
    for (let x = 0; x < 70; x++) input.rgba.set([165, 27, 22, 255], at(x, y) * 4);
  }
  const { additions } = proposeSurroundings(input);
  assert.equal(additions[at(69, 120)], 0);
  assert.ok(additions[at(70, 120)] > 0 && additions[at(70, 120)] < 50);
  assert.ok(additions[at(72, 120)] > additions[at(70, 120)]);
  assert.equal(additions[at(78, 120)], 255);
}

console.log("mask_surroundings: soft proposal checks passed");
