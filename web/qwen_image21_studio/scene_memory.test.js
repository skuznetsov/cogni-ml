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
