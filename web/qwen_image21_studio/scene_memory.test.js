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
