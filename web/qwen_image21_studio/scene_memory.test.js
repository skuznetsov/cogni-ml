const test = require("node:test");
const assert = require("node:assert/strict");
const m = require("./scene_memory.js");

test("default pose and clamping match the token grid", () => {
  assert.deepEqual(m.DEFAULT, {ninja: {x: 2, y: 4, z: 1}, box: {x: 18, y: 15, z: 2}});
  assert.equal(m.clamp(-2), 0);
  assert.equal(m.clamp(21), 20);
  assert.equal(m.clamp(4.6), 5);
});

test("cover retains the selected pose and puts the other memory in front", () => {
  for (const id of m.IDS) {
    const original = m.clone(m.DEFAULT);
    const covered = m.cover(original, id);
    assert.deepEqual(original, m.DEFAULT);
    assert.equal(covered[id].x, original[id].x);
    assert.equal(covered[id].y, original[id].y);
    assert.equal(m.front(covered), m.other(id));
    assert.equal(m.visibility(covered, id), 0);
    assert.equal(m.visibility(covered, m.other(id)), 1);
    const revealed = m.reveal(covered, id);
    assert.equal(m.overlap(revealed.ninja, revealed.box), 0);
    assert.equal(m.visibility(revealed, id), 1);
  }
});

test("central occluder can be revealed by moving both memories", () => {
  const s = m.cover({ninja: {x: 10, y: 10, z: 1}, box: {x: 10, y: 10, z: 2}}, "ninja");
  const r = m.reveal(s, "ninja");
  assert.equal(m.overlap(r.ninja, r.box), 0);
  assert.equal(m.visibility(s, "ninja"), 0);
  for (const id of m.IDS) for (const axis of ["x", "y"]) {
    assert.ok(r[id][axis] >= 0 && r[id][axis] <= 20);
  }
});

test("layer ties favor the box and front changes do not alter positions", () => {
  const s = m.clone(m.DEFAULT);
  s.box.z = s.ninja.z;
  assert.equal(m.front(s), "box");
  const n = m.bringFront(s, "ninja");
  assert.equal(m.front(n), "ninja");
  assert.equal(n.ninja.x, s.ninja.x);
  assert.equal(n.box.y, s.box.y);
});

test("partial occlusion measures overlap on the token grid", () => {
  const s = {ninja: {x: 0, y: 0, z: 1}, box: {x: 6, y: 6, z: 2}};
  assert.equal(m.overlap(s.ninja, s.box), 36);
  assert.equal(m.visibility(s, "ninja"), 0.75);
});

function masks() {
  return {ninja: new Uint8Array(192 * 192), box: new Uint8Array(192 * 192)};
}
test("cutout hit testing follows alpha gaps and depth", () => {
  const a = masks(), s = {ninja: {x: 0, y: 0, z: 1}, box: {x: 0, y: 0, z: 2}, cover: "none"};
  a.ninja[10] = 255; a.ninja[11] = 255; a.box[11] = 255;
  assert.equal(m.cutoutHit(s, a, 10, 0), "ninja");
  assert.equal(m.cutoutHit(s, a, 11, 0), "box");
  assert.equal(m.cutoutHit(m.bringFront(s, "ninja"), a, 11, 0), "ninja");
  assert.equal(m.cutoutHit(s, a, 12, 0), null);
  assert.equal(m.cutoutHit({...s, cover: "box"}, a, 10, 0), null);
});
test("cutout visibility accounts for alpha, shutter and moving objects", () => {
  const a = masks(), s = {ninja: {x: 0, y: 0, z: 1}, box: {x: 0, y: 0, z: 2}, cover: "none"};
  a.ninja[10] = 255; a.ninja[11] = 255; a.box[11] = 255;
  assert.equal(m.cutoutVisibility(s, a, "ninja"), 0.5);
  assert.equal(m.cutoutVisibility(s, a, "box"), 1);
  assert.equal(m.cutoutVisibility({...s, cover: "ninja"}, a, "ninja"), 0);
  assert.equal(m.cutoutVisibility({...s, cover: "ninja"}, a, "box"), 0);
  const moved = m.clone(s); moved.box.x = 1;
  assert.equal(m.cutoutVisibility(moved, a, "ninja"), 1);
  assert.equal(s.box.x, 0);
});
test("scene snapshots preserve background and shutter without sharing poses", () => {
  const s = {...m.clone(m.DEFAULT), background: "sand", cover: "ninja"};
  const next = m.clone(s); next.ninja.x++; next.background = "slate"; next.cover = "none";
  assert.equal(s.background, "sand"); assert.equal(s.cover, "ninja");
  assert.notEqual(next.ninja.x, s.ninja.x);
});

test("affine coordinates rotate clockwise around the crop center and invert", () => {
  const t = m.transform({x: 2.25, y: 3.5, angle: 90, scale: 1.5});
  const center = m.world(t, 96, 96), right = m.world(t, 112, 96);
  assert.deepEqual(center, {x: 132, y: 152});
  assert.ok(Math.abs(right.x - 132) < 1e-9);
  assert.ok(Math.abs(right.y - 176) < 1e-9);
  const p = m.local(t, right.x, right.y);
  assert.ok(Math.abs(p.x - 112) < 1e-9 && Math.abs(p.y - 96) < 1e-9);
});

test("affine hit testing and shutter follow the same pose", () => {
  const a = masks(), s = {ninja: {x: 2.25, y: 3.5, z: 2, angle: 90, scale: 0.5},
    box: {x: 18, y: 15, z: 1}, cover: "none"};
  a.ninja[96 * 192 + 112] = 255;
  const p = m.world(m.transform(s.ninja), 112.5, 96.5);
  assert.equal(m.cutoutHit(s, a, p.x, p.y), "ninja");
  assert.equal(m.cutoutHit({...s, cover: "ninja"}, a, p.x, p.y), null);
  assert.equal(m.cutoutHit(s, a, -1, 0), null);
});

test("cutout visibility accounts for clipping and transformed shutter", () => {
  const a = masks(); a.ninja.fill(255);
  const s = {ninja: {x: 20, y: 20, z: 2, scale: 1.5, angle: 0},
    box: {x: 0, y: 0, z: 1}, cover: "none"};
  const v = m.cutoutVisibility(s, a, "ninja");
  assert.ok(v > 0 && v < 1);
  assert.equal(m.cutoutVisibility({...s, cover: "ninja"}, a, "ninja"), 0);
});

test("affine payload omits defaults; legacy payload rounds without mutating the scene", () => {
  const s = {...m.clone(m.DEFAULT), background: "sand", cover: "box"};
  s.ninja = {...s.ninja, x: 2 + 1 / 64, angle: 0, scale: 1};
  s.box = {...s.box, angle: -45, scale: 1.25};
  assert.equal(m.fine(2 + 0.01), 2 + 1 / 64);
  assert.deepEqual(m.cutoutPose(s, true).ninja, {x: 2 + 1 / 64, y: 4, z: 1});
  assert.deepEqual(m.cutoutPose(s, true).box, s.box);
  assert.deepEqual(m.cutoutPose(s, false).ninja, {x: 2, y: 4, z: 1});
  assert.deepEqual(m.legacyPose(s).box, {x: 18, y: 15, z: 2});
  assert.equal(s.box.angle, -45);
});

test("an opaque square hides the rear crop across quarter turns and fractional edges", () => {
  const front = {x: 2.015625, y: 2.5, angle: 21, scale: 0.93};
  assert(m.encloses(front, {...front, angle: 111}));
  assert(m.encloses(front, {...front, angle: -5, scale: 0.6}));
  assert(!m.encloses(front, {...front, angle: 111, x: 2.03125}));
});

test("a fully covered crop has no clickable or visible half-pixel edge", () => {
  const a = masks(); a.ninja.fill(255); a.box.fill(255);
  const box = {x: 2.03125, y: 2.03125, angle: 0, z: 2};
  const s = {box, ninja: {...box, angle: 90, z: 1}, cover: "none"};
  assert.equal(m.cutoutVisibility(s, a, "ninja"), 0);
  assert.equal(m.cutoutHit(s, a, 224.5, 170.5), null);
  assert.equal(m.cutoutHit(s, a, 151, 101), "box");
});

function rig(side = 1) {
  const mirror = x => side === 1 ? x : 192 - x;
  return m.parseRig({elbow: {x: mirror(150), y: 100}, palm: {x: mirror(179), y: 96},
    shoulder: {x: mirror(130), y: 100}, body: {x: mirror(110), y: 110},
    side, radius: 44, limit_y: 122, root_x: mirror(132)});
}
test("rig metadata is required and malformed metadata fails closed", () => {
  const r = rig();
  assert.ok(r);
  assert.deepEqual(m.parseRig(JSON.stringify(r)), r);
  for (const value of [null, "", "{", {}, {...r, side: 0}, {...r, radius: NaN},
    {...r, radius: 1}, {...r, palm: {x: 200, y: 10}}, {...r, body: null},
    {...r, limit_y: 0}, {...r, root_x: 190}, {...r, shoulder: r.palm}, {...r, body: r.elbow},
    {...r, side: -1}, {...r, palm: {x: 192, y: 98}}]) assert.equal(m.parseRig(value), null);
  assert.deepEqual(m.bendPoint(179, 96, 35, null), {x: 179, y: 96});
  const a = masks(); a.ninja[96 * 192 + 179] = 255;
  assert.equal(m.warpedMask(a.ninja, 35, null), a.ninja);
});

test("mirrored rigs preserve elbow radius and negative bends raise the palm", () => {
  for (const side of [1, -1]) for (const bend of [-55, -20, 0, 35]) {
    const r = rig(side), p = m.bendPoint(r.palm.x, r.palm.y, bend, r, false);
    assert.ok(Math.abs(Math.hypot(p.x - r.elbow.x, p.y - r.elbow.y) -
      Math.hypot(r.palm.x - r.elbow.x, r.palm.y - r.elbow.y)) < 1e-8);
    const q = m.bendPoint(p.x, p.y, bend, r);
    assert.ok(Math.abs(q.x - r.palm.x) < 1e-8 && Math.abs(q.y - r.palm.y) < 1e-8);
    if (bend < 0) assert.ok(p.y < r.palm.y);
    if (bend > 0) assert.ok(p.y > r.palm.y);
    const fixed = [r.body, r.shoulder, {x: r.elbow.x, y: 125}];
    for (const point of fixed) assert.deepEqual(m.bendPoint(point.x, point.y, bend, r), point);
  }
  assert.equal(m.bendValue(-100), -55);
  assert.equal(m.bendValue(100), 35);
  assert.equal(m.bendValue(2.7), 3);
});

test("bent cutout hit and visibility use the warped mask in global coordinates", () => {
  for (const side of [1, -1]) {
    const r = rig(side), a = masks();
    for (let y = 94; y <= 98; y++) for (let x = r.palm.x - 2; x <= r.palm.x + 2; x++)
      a.ninja[y * 192 + x] = 255;
    const s = {ninja: {x: 2, y: 3, z: 2, angle: 38, scale: 1.2, bend: 35},
      box: {x: 18, y: 15, z: 1}, cover: "none"};
    const warped = m.warpedMask(a.ninja, 35, r);
    assert.equal(m.warpedMask(a.ninja, 35, r), warped);
    const i = warped.findIndex(v => v > 0);
    assert.ok(i >= 0);
    const p = m.world(m.transform(s.ninja), i % 192 + .5, Math.floor(i / 192) + .5);
    assert.equal(m.cutoutHit(s, a, p.x, p.y, r), "ninja");
    assert.equal(m.cutoutHit({...s, cover: "ninja"}, a, p.x, p.y, r), null);
    assert.ok(m.cutoutVisibility(s, a, "ninja", r) > 0);
    assert.equal(a.ninja[96 * 192 + r.palm.x], 255);
  }
});

test("bend is retained only in affine cutout payloads and omitted at zero", () => {
  const s = {...m.clone(m.DEFAULT), background: "slate", cover: "none"};
  s.ninja.bend = -42;
  assert.equal(m.cutoutPose(s, true).ninja.bend, -42);
  assert.equal(m.cutoutPose(s, false).ninja.bend, undefined);
  assert.equal(m.legacyPose(s).ninja.bend, undefined);
  s.ninja.bend = 0;
  assert.equal(m.cutoutPose(s, true).ninja.bend, undefined);
});
