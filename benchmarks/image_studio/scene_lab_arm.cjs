#!/usr/bin/env node
// Run against a local Studio with affine cutouts and native decoders loaded.
'use strict';
const {chromium} = require('playwright-core');
const assert = require('node:assert/strict');

// An arm flag alone must never activate a rig. Exercise the real fetch path
// with the rig header removed, malformed, and structurally invalid.
async function checkInvalidRigs(browser, url, codec) {
  for (const mode of ['missing', 'malformed', 'invalid']) {
    const page = await browser.newPage();
    page.setDefaultTimeout(15000);
    let intercepted = 0;
    try {
      await page.route(/\/api\/scene-lab\/memory\/[^/]+\/background\.png(?:\?|$)/, async route => {
        const response = await route.fetch({timeout: 180000});
        const headers = {...response.headers()};
        assert.equal(headers['x-scene-arm'], '1');
        assert(headers['x-scene-arm-rig'], 'upstream rig header');
        if (mode === 'missing') delete headers['x-scene-arm-rig'];
        if (mode === 'malformed') headers['x-scene-arm-rig'] = '{';
        if (mode === 'invalid') {
          const rig = JSON.parse(headers['x-scene-arm-rig']);
          rig.side = 0;
          headers['x-scene-arm-rig'] = JSON.stringify(rig);
        }
        intercepted++;
        await route.fulfill({response, headers});
      });
      await page.goto(new URL('/scene-lab/memory', url).href);
      const ready = () => page.waitForFunction(() => document.querySelector('#layout-status').textContent.endsWith('Ready'));
      await ready();
      await page.selectOption('#codec', codec);
      await ready();
      await page.selectOption('#assembly', 'cutout');
      await page.click('[data-object="ninja"]');
      assert(intercepted > 0, mode + ' header intercepted');
      assert(await page.locator('#palm-handle').isHidden(), mode + ' palm disabled');
      assert(await page.locator('#arm-controls').isHidden(), mode + ' arm controls disabled');
      assert(await page.locator('#arm-landmarks').isHidden(), mode + ' landmarks disabled');
      assert(await page.locator('#transform-controls').isVisible(), mode + ' ordinary controls available');
      await page.locator('#x').evaluate(el => {
        el.value = String(Number(el.value) + 1);
        el.dispatchEvent(new Event('input', {bubbles: true}));
        el.dispatchEvent(new Event('change', {bubbles: true}));
      });
      assert(await page.locator('#undo').isEnabled(), mode + ' ordinary movement remains usable');
    } finally { await page.close(); }
  }
}

async function main() {
  const url = process.argv[2];
  assert(url && ['localhost', '127.0.0.1'].includes(new URL(url).hostname), 'local Studio URL required');
  const browser = await chromium.launch({headless: true, executablePath: chromium.executablePath()});
  try {
    for (const codec of ['qwen', 'ideogram']) {
      const page = await browser.newPage({viewport: {width: 1360, height: 1060}});
      page.setDefaultTimeout(15000);
      const errors = [];
      page.on('pageerror', e => errors.push(e.message));
      page.on('console', m => { if (m.type() === 'error') errors.push(m.text()); });
      const base = '/api/scene-lab/memory/' + codec + '/';
      const exports = new Map();
      await page.route(/\/api\/scene-lab\/memory\/[^/]+\/(?:cutout-latent|cutout-decode|ninja-cutout\.f32)$/, async route => {
        const response = await route.fetch({timeout: 180000});
        exports.set(route.request().url(), await response.body());
        await route.fulfill({response});
      });
      const scene = async () => {
        const [r] = await Promise.all([
          page.waitForResponse(r => r.url().endsWith(base + 'cutout-latent') && r.request().method() === 'POST', {timeout: 180000}),
          page.click('#export-scene')
        ]);
        assert.equal(r.status(), 200, 'scene export');
        const bytes = exports.get(r.url());
        assert(bytes && bytes.length, 'scene bytes');
        return {state: r.request().postDataJSON(), bytes};
      };
      const object = async () => {
        const [r] = await Promise.all([
          page.waitForResponse(r => r.url().endsWith(base + 'ninja-cutout.f32'), {timeout: 180000}),
          page.click('#export-object')
        ]);
        assert.equal(r.status(), 200, 'stored object export');
        return exports.get(r.url());
      };
      const native = async state => {
        const [r] = await Promise.all([
          page.waitForResponse(r => r.url().endsWith(base + 'cutout-decode') && r.request().method() === 'POST', {timeout: 180000}),
          page.click('#decode')
        ]);
        assert.equal(r.status(), 200, 'native decode');
        assert.deepEqual(r.request().postDataJSON(), state);
        await page.waitForFunction(() => !document.querySelector('#native-image').hidden, null, {timeout: 180000});
        await page.locator('#native-image').evaluate(img => img.decode());
        const bytes = exports.get(r.url());
        assert(bytes.length, 'native image bytes');
        return bytes;
      };
      const set = async (id, value) => {
        await page.locator('#' + id).evaluate((el, value) => {
          el.value = String(value);
          el.dispatchEvent(new Event('input', {bubbles: true}));
          el.dispatchEvent(new Event('change', {bubbles: true}));
        }, value);
        assert.equal(Number(await page.locator('#' + id).inputValue()), value, id);
      };
      let rig;
      // Project measured image landmarks through the object's pose.
      const project = (p, q) => {
        const a = (p.angle || 0) * Math.PI / 180;
        const dx = (q.x - 96) * (p.scale ?? 1), dy = (q.y - 96) * (p.scale ?? 1);
        return {x: p.x * 16 + 96 + dx * Math.cos(a) - dy * Math.sin(a),
          y: p.y * 16 + 96 + dx * Math.sin(a) + dy * Math.cos(a)};
      };
      const palm = (p, bend) => {
        const a = bend * rig.side * Math.PI / 180;
        const dx = rig.palm.x - rig.elbow.x, dy = rig.palm.y - rig.elbow.y;
        return project(p, {x: rig.elbow.x + dx * Math.cos(a) - dy * Math.sin(a),
          y: rig.elbow.y + dx * Math.sin(a) + dy * Math.cos(a)});
      };
      const viewportPoint = (rect, p) => ({x: rect.x + rect.width * p.x / 512, y: rect.y + rect.height * p.y / 512});
      const checkCenter = async (selector, point) => {
        const rect = await page.locator('#memory-canvas').boundingBox();
        const expected = viewportPoint(rect, point);
        const hit = await page.locator(selector).boundingBox();
        assert(hit && Math.abs(hit.x + hit.width / 2 - expected.x) < 3 &&
          Math.abs(hit.y + hit.height / 2 - expected.y) < 3, selector + ' follows measured landmark');
        return hit;
      };
      const checkPins = async pose => {
        for (const name of ['elbow', 'shoulder', 'body']) {
          await checkCenter('#arm-landmarks [data-landmark="' + name + '"]', project(pose, rig[name]));
        }
      };
      const dragPalm = async (pose, from, to) => {
        await page.locator('#palm-handle').scrollIntoViewIfNeeded();
        const rect = await page.locator('#memory-canvas').boundingBox();
        const start = viewportPoint(rect, palm(pose, from));
        const end = viewportPoint(rect, palm(pose, to));
        await checkCenter('#palm-handle', palm(pose, from));
        await checkPins(pose);
        await page.mouse.move(start.x, start.y);
        await page.mouse.down();
        await page.mouse.move(end.x, end.y, {steps: 12});
        await page.mouse.up();
        await checkCenter('#palm-handle', palm(pose, to));
        await checkPins(pose);
      };
      const frame = () => page.locator('#memory-canvas').evaluate(c => c.toDataURL());
      try {
        await page.goto(new URL('/scene-lab/memory', url).href);
        const ready = () => page.waitForFunction(() => document.querySelector('#layout-status').textContent.endsWith('Ready'));
        await ready();
        await page.selectOption('#codec', codec);
        await ready();
        await page.selectOption('#assembly', 'cutout');
        await page.selectOption('#background', 'slate');
        await page.click('[data-object="ninja"]');
        const header = await page.request.get(new URL(base + 'background.png', url).href);
        assert.equal(header.headers()['x-scene-arm'], '1');
        rig = JSON.parse(header.headers()['x-scene-arm-rig'] || 'null');
        assert(rig && [1, -1].includes(rig.side), 'measured arm rig');
        for (const name of ['elbow', 'palm', 'shoulder', 'body']) {
          assert(rig[name] && ['x', 'y'].every(axis => Number.isFinite(rig[name][axis]) &&
            rig[name][axis] >= 0 && rig[name][axis] < 192), 'valid ' + name);
        }
        assert(['radius', 'limit_y', 'root_x'].every(k => Number.isFinite(rig[k])));
        assert.equal(header.headers()['x-scene-affine'], '1');
        assert.equal(header.headers()['x-scene-cutout'], '1');
        const initial = await scene(), originalFrame = await frame();
        const nativeRest = await native(initial.state);
        assert.equal(initial.state.ninja.bend || 0, 0);
        const stored = await object();
        const upstream = await page.request.get(new URL(base + 'ninja-cutout.f32', url).href);
        assert.deepEqual(stored, await upstream.body(), 'stored code matches upstream');
        assert(await page.locator('#undo').isDisabled(), 'fresh history');
        await dragPalm(initial.state.ninja, 0, -35);
        const bent = await scene();
        assert(Math.abs(bent.state.ninja.bend + 35) <= 2, 'upward drag bends arm counterclockwise');
        assert.deepEqual({...bent.state.ninja, bend: undefined}, {...initial.state.ninja, bend: undefined});
        assert.deepEqual(bent.state.box, initial.state.box);
        assert.equal(bent.state.background, initial.state.background);
        assert.notEqual(await frame(), originalFrame, 'proxy responds to bend');
        assert.deepEqual(await object(), stored, 'bend preserves stored code');
        const nativeBent = await native(bent.state);
        await page.click('#undo');
        const undone = await scene();
        assert.deepEqual(undone.state, initial.state);
        assert.deepEqual(undone.bytes, initial.bytes);
        assert(await page.locator('#undo').isDisabled(), 'one history entry per drag');
        assert(await page.locator('#native-image').isHidden(), 'undo invalidates native output');
        const nativeInitial = await native(undone.state);
        assert.deepEqual(nativeInitial, nativeRest, 'undo restores the native PNG');
        assert(!nativeBent.equals(nativeInitial), 'native decode responds to bend');
        await page.click('#redo');
        const redone = await scene();
        assert.deepEqual(redone.state, bent.state);
        assert.deepEqual(redone.bytes, bent.bytes);
        assert.deepEqual(await native(redone.state), nativeBent, 'redo restores the native PNG');
        await page.click('#reset-bend');
        assert.equal(Number(await page.locator('#bend').inputValue()), 0);
        assert.deepEqual((await scene()).state, initial.state);
        await set('bend', 25);
        const clockwise = await scene();
        assert.equal(clockwise.state.ninja.bend, 25, 'slider sets clockwise bend');
        assert.deepEqual(clockwise.state.box, initial.state.box);
        await page.click('#reset-bend');
        assert.deepEqual((await scene()).state, initial.state);
        await set('angle', 31);
        await set('scale', 1.17);
        const transformed = await scene();
        await dragPalm(transformed.state.ninja, 0, -40);
        const transformedBent = await scene();
        assert(Math.abs(transformedBent.state.ninja.bend + 40) <= 2, 'bend follows global transform');
        assert.deepEqual({...transformedBent.state.ninja, bend: undefined}, {...transformed.state.ninja, bend: undefined});
        assert.deepEqual(transformedBent.state.box, transformed.state.box);
        assert.deepEqual(await object(), stored);
        await native(transformedBent.state);
        await page.click('#cover');
        const covered = await scene();
        assert.equal(covered.state.cover, 'ninja');
        // The shutter must prevent interaction with the hidden palm.
        const canvas = page.locator('#memory-canvas');
        await canvas.scrollIntoViewIfNeeded();
        const rect = await canvas.boundingBox();
        const hidden = viewportPoint(rect, palm(covered.state.ninja, covered.state.ninja.bend));
        const intercepts = await page.evaluate(({x, y}) => {
          const el = document.elementFromPoint(x, y);
          return !!el && !!el.closest('#palm-handle');
        }, hidden);
        assert(!intercepts, 'hidden palm handle must not intercept pointer');
        await page.mouse.move(hidden.x, hidden.y);
        await page.mouse.down();
        await page.mouse.move(hidden.x, hidden.y - 25, {steps: 5});
        await page.mouse.up();
        assert.deepEqual((await scene()).state, covered.state, 'shutter prevents hidden bend or move');
        await page.click('#reveal');
        assert.deepEqual((await scene()).state, transformedBent.state);
        await page.setViewportSize({width: 375, height: 820});
        assert(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth), 'mobile overflow');
        for (const id of ['palm-handle', 'bend', 'reset-bend']) {
          const control = page.locator('#' + id);
          await control.scrollIntoViewIfNeeded();
          const box = await control.boundingBox();
          assert(box && box.width > 0 && box.x >= 0 && box.x + box.width <= 375, 'mobile ' + id);
        }
        assert.deepEqual(errors, []);
        console.log('Arm Studio verified:', codec);
      } finally { await page.close(); }
      await checkInvalidRigs(browser, url, codec);
    }
  } finally { await browser.close(); }
}
main().catch(e => { console.error(e); process.exitCode = 1; });
