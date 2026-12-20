#!/usr/bin/env node
// Run against a local Studio with multi-object rendering and both projections.
// Add --decode to exercise the native VAEs. Optional second argument saves screenshots.
'use strict';
const { chromium } = require('playwright-core');
const assert = require('node:assert/strict');
const fs = require('node:fs/promises');
const path = require('node:path');

async function main() {
  const args = process.argv.slice(2);
  const decode = args.includes('--decode');
  const [url, out] = args.filter(arg => arg !== '--decode');
  assert(url && ['localhost', '127.0.0.1'].includes(new URL(url).hostname), 'local Studio URL required');
  if (out) await fs.mkdir(out, {recursive: true});
  const browser = await chromium.launch({headless: true, executablePath: chromium.executablePath()});
  try {
    const page = await browser.newPage({viewport: {width: 1360, height: 1060}});
    page.setDefaultTimeout(15000);
    const errors = [];
    page.on('pageerror', error => errors.push(error.message));
    const ready = () => page.waitForFunction(() => document.querySelector('#latency').textContent.startsWith('Rendered'));
    const frame = async () => {
      await ready();
      return page.locator('#scene-canvas').evaluate(canvas => canvas.toDataURL());
    };
    const select = name => page.click('button[data-object="' + name + '"]');
    const values = () => page.evaluate(() => Object.fromEntries(
      ['x', 'y', 'z', 'angle', 'azimuth', 'elevation'].map(key => [key, Number(document.getElementById(key).value)])
    ));
    const set = async (key, value) => {
      await page.locator('#' + key).evaluate((input, next) => {
        input.value = String(next);
        input.dispatchEvent(new Event('input', {bubbles: true}));
        input.dispatchEvent(new Event('change', {bubbles: true}));
      }, value);
      await ready();
    };
    const selected = async name => {
      assert.equal(await page.locator('button[data-object="' + name + '"]').getAttribute('aria-pressed'), 'true');
    };
    const point = async (x, y) => {
      const canvas = page.locator('#scene-canvas');
      await canvas.scrollIntoViewIfNeeded();
      const box = await canvas.boundingBox();
      assert(box);
      return {x: box.x + box.width * x / 192, y: box.y + box.height * y / 192};
    };
    const clickAt = async (x, y) => {
      const p = await point(x, y);
      await page.mouse.click(p.x, p.y);
    };
    // Capture the Blob the real handler attached to the link. Save a file
    // once per codec to cross-check it, then avoid Chromium's bulk download cap.
    await page.addInitScript(() => {
      const bitmap = window.createImageBitmap;
      window.createImageBitmap = function (source, ...args) {
        if (source instanceof Blob) window.lastPng = source;
        return bitmap.call(this, source, ...args);
      };
      const create = URL.createObjectURL.bind(URL);
      let current;
      URL.createObjectURL = blob => {
        current = {url: create(blob), blob};
        return current.url;
      };
      document.addEventListener('click', event => {
        const link = event.target;
        if (!(link instanceof HTMLAnchorElement) || !link.download || link.href !== current?.url) return;
        if (!window.saveDownload) event.preventDefault();
        const reader = new FileReader();
        reader.onload = () => { window.exported = reader.result.split(',')[1]; };
        reader.readAsDataURL(current.blob);
      }, true);
    });
    const downloaded = new Set();
    const download = async codec => {
      const save = !downloaded.has(codec);
      await page.evaluate(save => {
        window.saveDownload = save;
        window.exported = null;
      }, save);
      const [file] = await Promise.all([
        save ? page.waitForEvent('download') : null,
        page.click('#export-' + codec)
      ]);
      await page.waitForFunction(() => !!window.exported);
      const bytes = Buffer.from(await page.evaluate(() => window.exported), 'base64');
      assert.equal(bytes.length, codec === 'qwen' ? 36864 : 73728);
      if (file) {
        assert.deepEqual(await fs.readFile(await file.path()), bytes);
        downloaded.add(codec);
      }
      return bytes;
    };
    const exports = async () => ({qwen: await download('qwen'), ideogram: await download('ideogram')});
    const capture = async () => ({canvas: await frame(), exports: await exports()});
    const objectValues = async name => { await select(name); return values(); };
    const screenshot = async name => {
      if (out) await page.screenshot({path: path.join(out, name + '.png'), fullPage: true});
    };
    await page.goto(new URL('/scene-lab', url).href);
    await ready();
    assert.equal(await page.locator('button[data-object]').count(), 3);
    const jade = await objectValues('jade');
    const amber = await objectValues('amber');
    const violet = await objectValues('violet');
    assert.deepEqual([jade.x, jade.y, jade.z, jade.angle], [52, 88, 78, 0]);
    assert.deepEqual([amber.x, amber.y, amber.z, amber.angle], [119, 96, 48, 30]);
    assert.deepEqual([violet.x, violet.y, violet.z, violet.angle], [101, 48, 70, -35]);
    await select('jade');
    await screenshot('objects-default');

    // A drag must modify one object and form one history entry.
    const original = await capture();
    const start = await point(jade.x, jade.y);
    await page.mouse.move(start.x, start.y);
    await page.mouse.down();
    const finish = await point(80, 120);
    await page.mouse.move(finish.x, finish.y, {steps: 12});
    await page.mouse.up();
    const moved = await capture();
    assert.notEqual(moved.canvas, original.canvas);
    const movedJade = await values();
    assert.deepEqual([movedJade.x, movedJade.y], [80, 120]);
    assert.deepEqual(await objectValues('amber'), amber);
    assert.deepEqual(await objectValues('violet'), violet);
    await select('jade');
    await page.click('#undo');
    assert.deepEqual(await capture(), original);
    await page.click('#redo');
    assert.deepEqual(await capture(), moved);
    await page.click('#undo');
    assert.deepEqual(await capture(), original);

    await set('angle', 45);
    const rotated = await capture();
    assert.notEqual(rotated.canvas, original.canvas);
    assert.deepEqual(await objectValues('amber'), amber);
    await select('jade');
    await page.click('#undo');
    assert.deepEqual(await capture(), original);
    await page.click('#redo');
    assert.deepEqual(await capture(), rotated);

    await page.click('[data-preset="overlap"]');
    await ready();
    const overlapJade = await objectValues('jade');
    const overlapAmber = await objectValues('amber');
    assert.deepEqual([overlapJade.x, overlapJade.y, overlapJade.z, overlapJade.angle], [96, 96, 84, 0]);
    assert.deepEqual([overlapAmber.x, overlapAmber.y, overlapAmber.z, overlapAmber.angle], [96, 96, 50, 0]);
    // Select the occluded object from the list, then hit the visible one.
    await selected('amber');
    await clickAt(96, 96);
    await selected('jade');
    await select('amber');
    await selected('amber');
    const frontJade = await capture();
    await screenshot('objects-overlap');
    await set('z', 105);
    const frontAmber = await capture();
    assert.notEqual(frontAmber.canvas, frontJade.canvas);
    assert.deepEqual(await objectValues('jade'), overlapJade);
    await clickAt(96, 96);
    await selected('amber');
    await screenshot('objects-depth-swapped');
    await page.click('#undo');
    assert.deepEqual(await capture(), frontJade);
    await page.click('#redo');
    assert.deepEqual(await capture(), frontAmber);
    await page.waitForFunction(() => location.hash.startsWith('#v2/') && location.hash.split('/')[7] === '105');
    const savedHash = new URL(page.url()).hash;
    await page.reload();
    assert.deepEqual(await capture(), frontAmber);
    assert.equal(new URL(page.url()).hash, savedHash);
    assert(await page.isDisabled('#undo'));

    if (decode) {
      async function native(codec) {
        await page.selectOption('#preview-mode', 'geometry');
        await ready();
        await page.selectOption('#preview-mode', codec);
        if (await page.isEnabled('#inspect-latent')) {
          const [response] = await Promise.all([
            page.waitForResponse('**/api/scene-lab/decode/' + codec, {timeout: 120000}),
            page.click('#inspect-latent')
          ]);
          assert.equal(response.status(), 200);
        }
        await page.waitForFunction(name =>
          document.querySelector('#stage-mode').textContent.toLowerCase() === name + ' latent decode',
          codec, {timeout: 120000});
        const png = Buffer.from(await page.evaluate(async () =>
          Array.from(new Uint8Array(await window.lastPng.arrayBuffer()))));
        assert.equal(png.readUInt32BE(16), 192);
        assert.equal(png.readUInt32BE(20), 192);
        const canvas = await page.locator('#scene-canvas').evaluate(canvas => canvas.toDataURL());
        return {png, canvas};
      }
      // Restore a history entry after reload by swapping depth back and forth.
      await select('amber');
      await set('z', 50);
      const before = {};
      for (const codec of ['qwen', 'ideogram']) before[codec] = await native(codec);
      await set('z', 105);
      const after = {};
      for (const codec of ['qwen', 'ideogram']) {
        after[codec] = await native(codec);
        assert(!after[codec].png.equals(before[codec].png), codec + ' must respond to depth swap');
        assert.notEqual(after[codec].canvas, before[codec].canvas);
      }
      await page.click('#undo');
      for (const codec of ['qwen', 'ideogram']) assert.deepEqual(await native(codec), before[codec]);
      await page.click('#redo');
      for (const codec of ['qwen', 'ideogram']) assert.deepEqual(await native(codec), after[codec]);
      await screenshot('objects-native-redo');
    }
    // Cancel a partial gesture, then branch after Undo with the third object.
    await page.selectOption('#preview-mode', 'geometry');
    await page.click('[data-preset="cast"]');
    const cast = await capture();
    const handle = await point(48, 88);
    await page.mouse.move(handle.x, handle.y);
    await page.mouse.down();
    await page.mouse.move(handle.x + 120, handle.y + 40, {steps: 6});
    await page.keyboard.press('Escape');
    await page.mouse.up();
    assert.deepEqual(await capture(), cast);
    await select('violet');
    await set('angle', 149);
    const changed = await capture();
    assert.notEqual(changed.canvas, cast.canvas);
    await page.click('#undo');
    assert.deepEqual(await capture(), cast);
    await set('z', 92);
    assert(await page.isDisabled('#redo'));
    await page.click('[data-preset="edge"]');
    await ready();
    await selected('jade');
    assert.deepEqual(await values(), {x: 45, y: 95, z: 72, angle: -30, azimuth: -25, elevation: 56});
    await page.selectOption('#scene-version', 'v1');
    await ready();
    await set('x', 18);
    await page.selectOption('#scene-version', 'v2');
    await ready();
    await page.keyboard.press('Control+z');
    await ready();
    assert.equal((await values()).x, 18);
    await page.keyboard.press('Control+Shift+z');
    assert.deepEqual(await capture(), original);
    const timings = await page.evaluate(async () => {
      const times = [];
      for (let i = 0; i < 26; i++) {
        const slider = document.querySelector(i % 2 ? '#z' : '#azimuth');
        slider.value = String(i % 2 ? 55 + i : 67 - i);
        const start = performance.now();
        slider.dispatchEvent(new Event('input'));
        slider.dispatchEvent(new Event('change'));
        await new Promise((resolve, reject) => {
          const timer = setTimeout(() => reject(new Error('Frame timeout')), 3000);
          function check() {
            if (!document.querySelector('#latency').textContent.startsWith('Rendered')) {
              requestAnimationFrame(check);
              return;
            }
            clearTimeout(timer);
            resolve();
          }
          requestAnimationFrame(check);
        });
        if (i >= 2) times.push(performance.now() - start);
      }
      return times.sort((a, b) => a - b);
    });
    await page.click('#reset');
    await ready();
    await page.setViewportSize({width: 375, height: 820});
    assert(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth));
    await screenshot('objects-mobile');
    assert.deepEqual(errors, []);
    console.log(JSON.stringify({objects: 3, previewMs: {p50: timings[11], p95: timings[22]}, drag: 'one history entry', depth: 'frontmost hit',
      geometryAndExports: 'byte-identical after undo/redo and reload', nativeDecode: decode, mobile: 'no overflow'}));
  } finally {
    await browser.close();
  }
}
main().catch(error => { console.error(error); process.exitCode = 1; });
