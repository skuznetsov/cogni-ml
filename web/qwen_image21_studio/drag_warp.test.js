'use strict';
const assert = require('node:assert/strict');
const warp = require('./drag_warp.js');

const w = 31, h = 19;
const src = new Uint8ClampedArray(w * h * 4);
const mask = new Uint8Array(w * h);
for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
  const i = y * w + x;
  src.set([x * 7, y * 11, (x * 13 + y * 7) % 256, 255], 4 * i);
  if (x >= 5 && x <= 11 && y >= 4 && y <= 12) mask[i] = 255;
}
const pixel = (a, x, y) => Array.from(a.slice(4 * (y * w + x), 4 * (y * w + x) + 4));
const state = warp.prepare(src, w, h, mask);
for (const mode of ['move', 'rotate', 'bend']) {
  assert.deepEqual(warp.render(state, { mode }), src);
  assert.deepEqual(warp.render(warp.prepare(src, w, h), { mode }), src);
}
const moved = warp.render(state, { mode: 'move', dx: 4, dy: 1 });
assert.deepEqual(pixel(moved, 12, 9), pixel(src, 8, 8));
assert.deepEqual(pixel(moved, 30, 18), pixel(src, 30, 18));
const shifted = warp.shiftedMask(state, { mode: 'move', dx: 4, dy: 1 });
assert.equal(shifted[9 * w + 12], 255);
assert.equal(shifted[4 * w + 5], 0);
assert.equal(warp.shiftedMask(warp.prepare(src, w, h), {}), null);
const central = warp.suggest(state, { x: 8, y: 8, dx: 4, dy: 0, mode: 'auto' });
assert.equal(central.mode, 'move');
const tangent = warp.suggest(state, { x: 11, y: 8, dx: 0, dy: 3, mode: 'auto' });
assert.equal(tangent.mode, 'rotate');
assert.ok(tangent.angle > 0);
const pinned = warp.suggest(state, { x: 8, y: 4, dx: 3, dy: 0, mode: 'auto', pin: { x: 8, y: 12 } });
assert.equal(pinned.mode, 'rotate');
assert.equal(pinned.cx, 8);
assert.equal(pinned.cy, 12);
assert.equal(warp.suggest(state, { x: 11, y: 8, dx: 0, dy: 3, mode: 'rotate' }).mode, 'rotate');
const free = warp.prepare(src, w, h);
assert.equal(warp.suggest(free, { x: 8, y: 8, dx: 3, dy: 1, mode: 'auto' }).mode, 'bend');
const bend = warp.render(state, { mode: 'bend', x: 8, y: 8, dx: 2, dy: 0, radius: 5 });
for (let i = 0; i < mask.length; i++) if (!mask[i]) {
  assert.deepEqual(bend.slice(4 * i, 4 * i + 4), src.slice(4 * i, 4 * i + 4));
}
assert.notDeepEqual(bend, src);
assert.throws(() => warp.prepare(src, w, h, new Uint8Array(1)), RangeError);

const rotation = { mode: 'rotate', cx: 8, cy: 8, angle: Math.PI / 2 };
const rotatedMask = warp.shiftedMask(state, rotation);
assert.equal(rotatedMask[5 * w + 12], 255);
assert.equal(rotatedMask[0], 0);
const rotated = warp.render(state, rotation);
assert.deepEqual(pixel(rotated, 12, 5), pixel(src, 5, 4));
const empty = warp.prepare(src, w, h, new Uint8Array(w * h));
assert.deepEqual(warp.render(empty, { mode: 'move', dx: 3, dy: 2 }), src);
assert.equal(warp.suggest(empty, { x: 8, y: 8, dx: 2 }).mode, 'bend');
const freeRotation = warp.suggest(free, { x: 8, y: 8, dx: 0, dy: 3, mode: 'rotate', radius: 6 });
assert.equal(freeRotation.mode, 'rotate');
assert.ok(freeRotation.angle > 0);
assert.notDeepEqual(warp.render(free, freeRotation), src);
assert.throws(() => warp.suggest(state, { mode: 'invalid' }), RangeError);

const vm = require('node:vm');
const fs = require('node:fs');
const context = vm.createContext({});
vm.runInContext(fs.readFileSync(require.resolve('./drag_warp.js'), 'utf8'), context);
assert.equal(typeof context.DragWarp.suggest, 'function');
const broad = warp.prepare(src, w, h, new Uint8Array(w * h).fill(255));
assert.equal(warp.suggest(broad, { x: 8, y: 8, dx: 3, dy: 0 }).mode, 'bend');
assert.equal(warp.suggest(broad, { x: 8, y: 8, dx: 3, dy: 0, pin: { x: 8, y: 15 } }).mode, 'rotate');
const horizontal = warp.suggest(free, { x: 8, y: 8, dx: 3, dy: 0, mode: 'rotate', radius: 6 });
assert.ok(horizontal.angle > 0);
assert.notDeepEqual(warp.render(free, horizontal), src);

// In strict mode a translation can only change the old and new footprints.
for (let i = 0; i < mask.length; i++) {
  if (!mask[i] && !shifted[i]) assert.deepEqual(moved.slice(4*i, 4*i+4), src.slice(4*i, 4*i+4));
}
assert.deepEqual(state.src, src);
assert.deepEqual(warp.render(state, { mode: 'move', dx: 4, dy: 1 }), moved);
const connected = warp.suggest(state, { x: 8, y: 4, dx: 2, dy: 0, pin: { x: 8, y: 12 }, clean: true });
assert.equal(connected.connected, true);
assert.deepEqual(pixel(warp.render(state, connected), 8, 12), pixel(src, 8, 12));
const edgeBend = warp.render(free, { mode: 'bend', x: 0, y: 3, dx: 3, dy: 0, radius: 8 });
for (let i = 3; i < edgeBend.length; i += 4) assert.equal(edgeBend[i], 255);
console.log('drag warp geometry tests passed');
