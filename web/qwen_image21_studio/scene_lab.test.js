"use strict";
const assert = require("node:assert/strict");
const {defaults, clamp, createPreviewQueue, createDecodeGuard, poseHash, readPose} = require("./scene_lab.js");

async function main() {
  const guard = createDecodeGuard();
  const firstDecode = guard.start();
  assert.equal(guard.current(firstDecode), true);
  guard.invalidate(); // Edit, undo, redo, or return to geometry.
  assert.equal(guard.current(firstDecode), false);
  const secondDecode = guard.start();
  const thirdDecode = guard.start();
  assert.equal(guard.current(secondDecode), false, "superseded decode must not paint");
  assert.equal(guard.current(thirdDecode), true);
  const pose = {...defaults, x: 18, azimuth: -135};
  assert.deepEqual(readPose(poseHash(pose)), pose);
  for (const bad of ["#v1/52/88/39/12/45", "#v1/0/0/0/0/0", "#v1/52/88/78/12/45/6", "#other"]) {
    assert.deepEqual(readPose(bad), defaults);
  }
  const intermediate = [];
  const scheduled = [], requests = [], paints = [], errors = [];
  const queue = createPreviewQueue({
    schedule: callback => scheduled.push(callback),
    request: scene => new Promise((resolve, reject) => requests.push({scene, resolve, reject})),
    paint: (result, scene) => paints.push({result, scene}),
    progress: (result, owner) => intermediate.push({result, owner}),
    fail: error => errors.push(error)
  });
  const initial = {...defaults};
  queue.update(initial);
  initial.x = 99;
  const first = scheduled.shift()();
  assert.equal(requests[0].scene.x, 52, "snapshot must be copied");
  queue.update({...defaults, x: 70});
  queue.update({...defaults, x: 100});
  assert.equal(scheduled.length, 0, "no overlapping requests");
  requests[0].resolve("stale");
  await first;
  assert.deepEqual(paints, [], "stale response must not paint");
  const second = scheduled.shift()();
  assert.equal(requests[1].scene.x, 100, "only the latest scene is requested");
  requests[1].resolve("fresh");
  await second;
  assert.equal(paints[0].result, "fresh");
  queue.update(defaults);
  const third = scheduled.shift()();
  queue.update({...defaults, y: 100});
  requests[2].reject(new Error("stale failure"));
  await third;
  assert.deepEqual(errors, [], "stale failures must not surface");
  const fourth = scheduled.shift()();
  requests[3].reject(new Error("current failure"));
  await fourth;
  assert.equal(errors[0].message, "current failure");
  const gesture = {};
  queue.update(defaults, gesture);
  const fifth = scheduled.shift()();
  queue.update({...defaults, x: 80}, gesture);
  requests[4].resolve("in motion");
  await fifth;
  assert.deepEqual(intermediate, [{result: "in motion", owner: gesture}]);
  assert.equal(paints.length, 1);
  const sixth = scheduled.shift()();
  queue.update(defaults, {});
  requests[5].resolve("previous gesture");
  await sixth;
  assert.equal(intermediate.length, 1);
  assert.equal(clamp("x", 999), 174);
  assert.equal(clamp("elevation", 10), 30);
  console.log("Scene Lab queue and bounds checks passed");
}
main().catch(error => { console.error(error); process.exitCode = 1; });
