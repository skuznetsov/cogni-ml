#!/usr/bin/env node
// Run against a local Studio with affine cutouts and native decoders loaded.
'use strict';
const {chromium} = require('playwright-core');
const assert = require('node:assert/strict');

async function main() {
  const url = process.argv[2];
  assert(url && ['localhost', '127.0.0.1'].includes(new URL(url).hostname), 'local Studio URL required');
  const browser = await chromium.launch({headless: true, executablePath: chromium.executablePath()});
  try {
    const page = await browser.newPage({viewport: {width: 1360, height: 1060}});
    page.setDefaultTimeout(15000);
    const errors = [];
    page.on('pageerror', e => errors.push(e.message));
    page.on('console', m => { if (m.type() === 'error') errors.push(m.text()); });
    const ready = () => page.waitForFunction(() => document.querySelector('#layout-status').textContent.endsWith('Ready'));
    const select = async id => {
      await page.click('[data-object="' + id + '"]');
      assert.equal(await page.locator('[data-object="' + id + '"]').getAttribute('aria-pressed'), 'true');
    };
    const set = async (id, value) => {
      await page.locator('#' + id).evaluate((el, value) => {
        el.value = String(value);
        el.dispatchEvent(new Event('input', {bubbles: true}));
        el.dispatchEvent(new Event('change', {bubbles: true}));
      }, value);
      assert.equal(Number(await page.locator('#' + id).inputValue()), value, id);
    };
    const frame = () => page.locator('#memory-canvas').evaluate(c => c.toDataURL());
    const sameFrame = async (a, b) => {
      const diff = await page.evaluate(async ([a, b]) => {
        const pixels = async url => {
          const image = new Image(); image.src = url; await image.decode();
          const c = document.createElement('canvas'); c.width = c.height = 512;
          const ctx = c.getContext('2d'); ctx.drawImage(image, 0, 0);
          return ctx.getImageData(0, 0, 512, 512).data;
        };
        const [x, y] = await Promise.all([pixels(a), pixels(b)]);
        let sum = 0;
        for (let i = 0; i < x.length; i++) sum += Math.abs(x[i] - y[i]);
        return sum / x.length;
      }, [a, b]);
      // Chromium can switch canvas raster backends after pixel readback.
      assert(diff < 1, 'restored proxy mean pixel difference ' + diff);
    };
    const base = codec => '/api/scene-lab/memory/' + codec + '/';
    // Capture upstream bytes before Chromium consumes the response as a Blob.
    // Chromium can suppress repeated automatic downloads and omit their bodies.
    const exports = new Map();
    await page.route(/\/api\/scene-lab\/memory\/[^/]+\/(?:cutout-latent|(?:ninja|box)-cutout\.f32)$/, async route => {
      const response = await route.fetch({timeout: 180000});
      exports.set(route.request().url(), await response.body());
      await route.fulfill({response});
    });
    const downloadObject = async codec => {
      // Chromium may suppress repeated automatic downloads. Inspect the actual
      // response consumed by the export button for every comparison.
      const [response] = await Promise.all([
        page.waitForResponse(r => r.url().endsWith(base(codec) + selected + '-cutout.f32')),
        page.click('#export-object')
      ]);
      assert.equal(response.status(), 200, 'object export response');
      const bytes = exports.get(response.url());
      assert(bytes && bytes.length, 'empty object export');
      return bytes;
    };
    let selected = 'ninja';
    const choose = async id => { await select(id); selected = id; };
    const scene = async codec => {
      const [response] = await Promise.all([
        page.waitForResponse(r => r.url().endsWith(base(codec) + 'cutout-latent') && r.request().method() === 'POST', {timeout: 180000}),
        page.click('#export-scene')
      ]);
      assert.equal(response.status(), 200, 'scene export response');
      const bytes = exports.get(response.url());
      assert(bytes && bytes.length, 'empty scene export');
      return {state: response.request().postDataJSON(), bytes};
    };
    const magic = (bytes, expected) => assert.equal(bytes.subarray(0, 4).toString('ascii'), expected);
    const checkProxy = async (codec, state) => {
      const error = await page.evaluate(async ({base, state}) => {
        const load = async name => createImageBitmap(await (await fetch(base + name + '.png')).blob());
        const [bg, ninja, box] = await Promise.all([load(state.background), load('ninja-cutout'), load('box-cutout')]);
        const c = document.createElement('canvas'); c.width = c.height = 512;
        const ctx = c.getContext('2d'); ctx.drawImage(bg, 0, 0);
        const top = state.ninja.z > state.box.z ? 'ninja' : 'box';
        for (const id of [top === 'ninja' ? 'box' : 'ninja', top]) {
          const p = state[id]; ctx.save();
          ctx.translate(p.x * 16 + 96, p.y * 16 + 96);
          ctx.rotate((p.angle || 0) * Math.PI / 180); ctx.scale(p.scale || 1, p.scale || 1);
          ctx.drawImage(id === 'ninja' ? ninja : box, -96, -96); ctx.restore();
        }
        const expected = ctx.getImageData(0, 0, 512, 512).data;
        const actual = document.querySelector('#memory-canvas').getContext('2d').getImageData(0, 0, 512, 512).data;
        let diff = 0;
        for (let i = 0; i < actual.length; i++) diff += Math.abs(actual[i] - expected[i]);
        return diff / actual.length;
      }, {base: base(codec), state});
      assert(error < 2, 'proxy must match independently composited affine cutouts, mean error ' + error);
    };
    await page.goto(new URL('/scene-lab/memory', url).href);
    await ready();
    for (const codec of ['qwen', 'ideogram']) {
      console.log('Checking affine Studio:', codec);
      await page.selectOption('#codec', codec);
      await ready();
      await page.selectOption('#assembly', 'cutout');
      await page.selectOption('#background', 'slate');
      await page.click('#reset');
      const response = await page.request.get(new URL(base(codec) + 'background.png', url).href);
      assert.equal(response.status(), 200);
      assert.equal(response.headers()['x-scene-affine'], '1');
      assert.equal(response.headers()['x-scene-cutout'], '1');
      const original = await frame(), initial = await scene(codec);
      magic(initial.bytes, 'SLM1');
      const objects = {};
      for (const id of ['ninja', 'box']) {
        await choose(id);
        objects[id] = await downloadObject(codec);
        const r = await page.request.get(new URL(base(codec) + id + '-cutout.f32', url).href);
        assert.deepEqual(objects[id], await r.body());
      }
      for (const [id, dx, dy, angle, scale] of [
        ['ninja', 0.25, 0.5, 31, 1.17], ['box', -0.25, -0.5, -23, 0.83]
      ]) {
        await choose(id);
        const p = initial.state[id];
        await set('x', p.x + dx / 16);
        await set('y', p.y + dy / 16);
        await set('angle', angle);
        await set('scale', scale);
        const transformed = await scene(codec);
        magic(transformed.bytes, 'SLM2');
        assert.deepEqual(transformed.state[id], {...p, x: p.x + dx / 16, y: p.y + dy / 16, angle, scale});
        const other = id === 'ninja' ? 'box' : 'ninja';
        if (id === 'ninja') assert.deepEqual(transformed.state[other], initial.state[other]);
        assert.deepEqual(await downloadObject(codec), objects[id], 'transform must preserve stored code');
        assert((await frame()) !== original, 'proxy must change');
        // Find an opaque source pixel and map it through the pose to test hit selection.
        const hit = await page.evaluate(async ({path, p, angle, scale}) => {
          const im = await createImageBitmap(await (await fetch(path)).blob());
          const c = document.createElement('canvas'); c.width = c.height = 192;
          const ctx = c.getContext('2d'); ctx.drawImage(im, 0, 0);
          const a = ctx.getImageData(0, 0, 192, 192).data;
          const t = angle * Math.PI / 180;
          for (let y = 72; y < 144; y++) for (let x = 72; x < 144; x++) {
            if (a[(y * 192 + x) * 4 + 3] < 250) continue;
            const dx = (x + 0.5 - 96) * scale, dy = (y + 0.5 - 96) * scale;
            return {x: p.x * 16 + 96 + dx * Math.cos(t) - dy * Math.sin(t),
              y: p.y * 16 + 96 + dx * Math.sin(t) + dy * Math.cos(t)};
          }
          throw Error('No opaque central pixel');
        }, {path: base(codec) + id + '-cutout.png', p: transformed.state[id], angle, scale});
        await choose(other);
        const canvas = page.locator('#memory-canvas');
        await canvas.scrollIntoViewIfNeeded();
        const rect = await canvas.boundingBox();
        await page.mouse.click(rect.x + rect.width * hit.x / 512, rect.y + rect.height * hit.y / 512);
        assert.equal(await page.locator('[data-object="' + id + '"]').getAttribute('aria-pressed'), 'true', 'transformed hit');
        selected = id;
      }
      const both = await scene(codec), bothFrame = await frame();
      await checkProxy(codec, both.state);
      // A quarter-pixel keyboard move must survive serialization and undo.
      await choose('box');
      await page.locator('#memory-canvas').focus();
      await page.keyboard.press('Shift+ArrowRight');
      const nudged = await scene(codec);
      assert.equal(nudged.state.box.x, both.state.box.x + 1 / 64);
      assert.deepEqual(nudged.state.ninja, both.state.ninja);
      await page.click('#undo'); await sameFrame(await frame(), bothFrame);
      await page.click('#redo'); assert.deepEqual((await scene(codec)).state, nudged.state);
      await page.click('#undo'); await sameFrame(await frame(), bothFrame);
      const [native] = await Promise.all([
        page.waitForResponse(r => r.url().endsWith(base(codec) + 'cutout-decode') && r.request().method() === 'POST', {timeout: 180000}),
        page.click('#decode')
      ]);
      assert.equal(native.status(), 200);
      assert.deepEqual(native.request().postDataJSON(), both.state);
      await page.waitForFunction(() => !document.querySelector('#native-image').hidden, null, {timeout: 180000});
      await page.locator('#native-image').evaluate(img => img.decode());
      console.log('Native decode verified:', codec);
      await choose('ninja');
      await page.click('#cover');
      const covered = await scene(codec);
      assert.equal(covered.state.cover, 'ninja'); magic(covered.bytes, 'SLM2');
      assert((await frame()) !== bothFrame, 'cover changes proxy');
      assert.deepEqual(await downloadObject(codec), objects.ninja);
      await page.click('#undo'); await sameFrame(await frame(), bothFrame);
      await page.click('#redo'); assert.deepEqual((await scene(codec)).state, covered.state);
      await page.click('#reveal'); await sameFrame(await frame(), bothFrame);
      for (const id of ['ninja', 'box']) {
        await choose(id);
        await page.click('#reset-transform');
        assert.equal(Number(await page.locator('#angle').inputValue()), 0);
        assert.equal(Number(await page.locator('#scale').inputValue()), 1);
      }
      await page.click('#reset');
      const restored = await scene(codec);
      assert.deepEqual(restored.state, initial.state);
      assert.deepEqual(restored.bytes, initial.bytes);
      await sameFrame(await frame(), original);
      assert(await page.locator('#native-image').isHidden(), 'edit invalidates native output');
    }
    await page.setViewportSize({width: 375, height: 820});
    assert(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth), 'mobile overflow');
    for (const id of ['angle', 'scale', 'reset-transform', 'x', 'y']) {
      const control = page.locator('#' + id);
      await control.scrollIntoViewIfNeeded();
      const box = await control.boundingBox();
      assert(box && box.width > 0 && box.x >= 0 && box.x + box.width <= 375, id);
    }
    assert.deepEqual(errors, []);
    console.log(JSON.stringify({codecs: ['qwen', 'ideogram'], affine: 'payload, hit, proxy, history, cover, exports, native decode', mobile: 'controls fit'}));
  } finally { await browser.close(); }
}
main().catch(e => { console.error(e); process.exitCode = 1; });
