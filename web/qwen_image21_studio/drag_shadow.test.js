'use strict';
const test = require('node:test');
const assert = require('node:assert/strict');
const warp = require('./drag_warp.js');

// A neutral tabletop brightens to the right. The cast shadow touches the
// right side of the block and fades along its slanted direction.
const w = 120, h = 72;
const src = new Uint8ClampedArray(w * h * 4);
const mask = new Uint8Array(w * h);
const ambient = x => Math.round(110 + x * 0.9);
const shadow = (x, y) => {
  const t = (x - 29) / 23;
  if (t < -0.3 || t >= 1) return 1;
  const center = 36 + 5 * t;
  const lateral = Math.max(0, 1 - ((y - center) / (7 * (1 - 0.45 * t))) ** 2);
  return 1 - 0.43 * Math.min(1, (t + 0.3) * 5) * (1 - t) ** 1.2 * lateral ** 2;
};
function fixture(withShadow) {
  const image = new Uint8ClampedArray(src);
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
    const i = y*w+x, p = 4*i;
    const v = ambient(x) * (withShadow ? shadow(x,y) : 1);
    image.set([v,v,v,255],p);
    if (x >= 17 && x <= 31 && y >= 23 && y <= 40) {
      mask[i] = 255;
      image.set([210,65,37,255],p);
    }
    // A second object near the selection must not be mistaken for shadow.
    if (x >= 38 && x <= 44 && y >= 16 && y <= 22) image.set([35,85,190,255],p);
  }
  return image;
}
const pixel = (a,x,y) => Array.from(a.slice(4*(y*w+x),4*(y*w+x)+4));
const near = (actual, expected, tolerance, message) => {
  for (let c=0;c<3;c++) assert.ok(Math.abs(actual[c]-expected) <= tolerance,
    `${message}: channel ${c}, got ${actual[c]}, expected ${expected}`);
  assert.equal(actual[3],255);
};
const options = { mode:'move', dx:48, dy:5, clean:true, shadow:true };

test('separates the cast shadow, restores the table and applies attenuation to the new ambient', () => {
  const image = fixture(true), original = new Uint8ClampedArray(image);
  const state = warp.prepare(image,w,h,mask);
  const out = warp.render(state,options);
  near(pixel(out,38,37),ambient(38),6,'old shadow restored');
  const attenuation = pixel(image,38,37)[0] / ambient(38);
  assert.ok(attenuation < 0.85,'fixture must contain a visible shadow');
  near(pixel(out,86,42),ambient(86)*attenuation,9,'shadow follows with ambient attenuation');
  assert.deepEqual(pixel(out,72,35),pixel(image,24,30),'opaque block moves unchanged');
  assert.deepEqual(pixel(out,40,19),pixel(image,40,19),'adjacent colored object untouched');
  assert.deepEqual(pixel(out,112,65),pixel(image,112,65),'distant table untouched');
  assert.deepEqual(image,original,'input remains immutable');
  assert.deepEqual(warp.render(state,options),out,'repeat render is stable');
});

test('small overlapping moves do not apply the same shadow twice', () => {
  const image = fixture(true), state = warp.prepare(image,w,h,mask);
  const out = warp.render(state,{...options,dx:3,dy:0});
  const attenuation = pixel(image,38,37)[0] / ambient(38);
  near(pixel(out,41,37),ambient(41)*attenuation,10,'overlapping shadow attenuation');
  assert.deepEqual(warp.render(state,{...options,dx:0,dy:0}),image,'zero move is identity');
});

test('shadow handling is opt in and requires cleaning', () => {
  const image = fixture(true), state = warp.prepare(image,w,h,mask);
  const { shadow: ignored, ...legacy } = options;
  assert.deepEqual(warp.render(state,legacy),warp.render(state,{...legacy,shadow:false}));
  assert.deepEqual(warp.render(state,{...options,clean:false}),
    warp.render(state,{...legacy,clean:false}));
});

test('a shadowless tabletop does not acquire a shadow', () => {
  const image = fixture(false), state = warp.prepare(image,w,h,mask);
  const out = warp.render(state,options);
  near(pixel(out,38,37),ambient(38),6,'old table');
  near(pixel(out,86,42),ambient(86),4,'new table remains unshadowed');
  assert.deepEqual(pixel(out,40,19),pixel(image,40,19));
  assert.deepEqual(pixel(out,72,35),pixel(image,24,30));
});

test('a hard-edged neutral object beside the mask is not a soft shadow', () => {
  const image = fixture(false);
  for (let y=28; y<38; y++) for (let x=32; x<46; x++) {
    image.set([86,86,86,255], 4*(y*w+x));
  }
  const state = warp.prepare(image,w,h,mask);
  assert.deepEqual(warp.render(state,options),warp.render(state,{...options,shadow:false}));
});

test('shadow preview skips colored objects at the destination and clips at the image edge', () => {
  const image = fixture(true);
  image.set([180,185,161,255],4*(42*w+86));
  const state = warp.prepare(image,w,h,mask);
  assert.deepEqual(pixel(warp.render(state,options),86,42),pixel(image,86,42));
  const clipped = warp.render(state,{...options,dx:83,dy:0});
  assert.deepEqual(pixel(clipped,1,38),pixel(image,1,38));
  near(pixel(clipped,38,37),ambient(38),6,'shadow restored when destination is clipped');
});

test('transparent edges, feathered masks and textured backgrounds use the previous fill', () => {
  for (const kind of ['transparent','feathered','textured']) {
    const image = fixture(true), selection = mask.slice();
    if (kind === 'transparent') image[4*(35*w+32)+3] = 100;
    if (kind === 'feathered') selection[35*w+31] = 127;
    if (kind === 'textured') {
      for (let i=0; i<w*h; i++) if (!selection[i] && (i%w+Math.floor(i/w))%2) image[4*i]=235;
    }
    const state = warp.prepare(image,w,h,selection);
    assert.deepEqual(warp.render(state,options),warp.render(state,{...options,shadow:false}),kind);
  }
});

test('the cached shadow stays separate from the object mask and other motion modes', () => {
  const image = fixture(true), state = warp.prepare(image,w,h,mask);
  const move = warp.suggest(state,{...options,x:24,y:30});
  assert.equal(move.shadow,true);
  const preview = warp.render(state,move);
  assert.notDeepEqual(preview,warp.render(state,{...move,shadow:false}));
  const selection = warp.shiftedMask(state,move);
  assert.equal(selection[42*w+86],0);
  assert.equal(selection[35*w+72],255);
  for (const mode of ['rotate','bend']) {
    const op = {...move,mode,angle:0.2};
    assert.deepEqual(warp.render(state,op),warp.render(state,{...op,shadow:false}));
  }
  assert.deepEqual(warp.render(state,move),preview);
});
