'use strict';
const test = require('node:test');
const assert = require('node:assert/strict');
const warp = require('./drag_warp.js');

// Periodic weave over a slowly varying lighting field. Keep the unobstructed
// image as ground truth so that a plausible but phase-shifted fill can fail.
const w = 144, h = 96;
const mask = new Uint8Array(w * h);
const truth = new Uint8ClampedArray(w * h * 4);
const image = new Uint8ClampedArray(truth.length);
for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
  const i = y*w+x;
  const u = 2*Math.PI*x/8, v = 2*Math.PI*y/10;
  const value = 122 + 0.20*x + 0.12*y +
    12*Math.cos(u) + 9*Math.cos(v) + 5*Math.cos(u)*Math.cos(v);
  truth.set([value, value, value, 255], 4*i);
  image.set(truth.subarray(4*i, 4*i+4), 4*i);
  if (x >= 24 && x < 56 && y >= 30 && y < 60) {
    mask[i] = 255;
    image.set([210, 55, 32, 255], 4*i);
  }
}
const options = { mode: 'move', clean: true, shadow: true, dx: 48, dy: 0 };

// Compare horizontal and vertical first differences in the interior. This
// removes most lighting offset while penalizing incorrect weave phase.
function reliefError(output) {
  let sum = 0, count = 0;
  for (let y = 34; y < 56; y++) for (let x = 28; x < 52; x++) {
    const i = y*w+x;
    for (const j of [i+1, i+w]) {
      const error = (output[4*j]-output[4*i]) - (truth[4*j]-truth[4*i]);
      sum += error*error;
      count++;
    }
  }
  return sum/count;
}

test('texture cleaning restores phase-sensitive relief in the old footprint', () => {
  const state = warp.prepare(image, w, h, mask);
  const legacy = warp.render(state, { ...options, texture: false });
  const restored = warp.render(state, { ...options, texture: true });
  const before = reliefError(legacy), after = reliefError(restored);
  assert.ok(before > 20, `fixture has measurable relief loss: ${before}`);
  assert.ok(after < before * 0.65, `relief error must improve: ${before} -> ${after}`);
  const shifted = warp.shiftedMask(state, options);
  for (let i = 0; i < mask.length; i++) {
    if (!mask[i] && !shifted[i]) {
      assert.deepEqual(restored.subarray(4*i, 4*i+4), image.subarray(4*i, 4*i+4),
        `outside footprints at ${i}`);
    }
  }
  assert.deepEqual(warp.render(state, { ...options, texture: true }), restored);
  assert.deepEqual(warp.render(state, { ...options, texture: false }), legacy);
});

test('texture is opt in and limited to clean moves', () => {
  const state = warp.prepare(image, w, h, mask);
  assert.deepEqual(warp.render(state, options), warp.render(state, { ...options, texture: false }));
  for (const op of [
    { ...options, clean: false },
    { ...options, mode: 'rotate', cx: 40, cy: 45, angle: 0.25 },
    { ...options, mode: 'bend', x: 40, y: 45, radius: 24 }
  ]) {
    assert.deepEqual(warp.render(state, { ...op, texture: true }),
      warp.render(state, { ...op, texture: false }));
  }
  assert.deepEqual(warp.render(state, { ...options, dx: 0, dy: 0, texture: true }), image);
});

test('grain comes from the table, under the moved shadow, without changing other pixels', () => {
  const table = new Uint8ClampedArray(image);
  let seed=173;
  for (let i=0;i<w*h;i++) {
    if (mask[i]) continue;
    seed=(Math.imul(1664525,seed)+1013904223)>>>0;
    const x=i%w, y=Math.floor(i/w);
    const shadow=Math.max(0, 1-Math.hypot(x-54,y-46)/19);
    const value=194+(seed>>>30)-42*shadow;
    table.set([value,value,value,255],4*i);
  }
  const state=warp.prepare(table,w,h,mask);
  const op=warp.suggest(state,{ ...options, x:40, y:45, texture:true });
  const old=warp.render(state,{...op,texture:false});
  const result=warp.render(state,op);
  let variation=0, changed=0, count=0;
  for (let i=0;i<w*h;i++) {
    if (!mask[i]) {
      for (let c=0;c<4;c++) assert.equal(result[4*i+c],old[4*i+c]);
      continue;
    }
    assert.deepEqual(result.slice(4*(i+op.dx),4*(i+op.dx)+4),table.slice(4*i,4*i+4));
    if (result[i*4] !== old[i*4]) changed++;
    if (mask[i+1]) {
      variation+=(result[4*i]-result[4*i+4])**2;
      count++;
    }
  }
  assert.ok(result[4*(46*w+60)]>187, 'remove the old cast shadow');
  assert.ok(result[4*(46*w+108)]<180, 'cast the new shadow');
  assert.ok(changed>100, 'a flat patch must not pass');
  const rms=Math.sqrt(variation/count);
  assert.ok(rms>0.8 && rms<2.7, 'keep local contrast comparable to the table');
  warp.render(state,{...op,shadow:false});
  assert.deepEqual(warp.render(state,op),result,'independent cached fills');
  assert.deepEqual(warp.render(state,{...op,texture:false}),old);
});

test('uncertain coverage and flat surfaces keep the previous fill', () => {
  for (const kind of ['transparent', 'feathered', 'flat']) {
    const selection=mask.slice(), src=image.slice();
    if (kind === 'feathered') selection[30*w+24]=128;
    if (kind === 'transparent') src[4*(30*w+23)+3]=80;
    if (kind === 'flat') for (let i=0;i<w*h;i++) if (!mask[i]) src.set([160,160,160,255],4*i);
    const state=warp.prepare(src,w,h,selection);
    assert.deepEqual(warp.render(state,{...options,texture:true}),warp.render(state,options),kind);
  }
});
