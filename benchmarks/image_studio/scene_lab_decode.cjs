#!/usr/bin/env node
// Run against a local Studio with both projection adapters and native VAEs.
'use strict';
const { chromium } = require('playwright-core');
const assert = require('node:assert/strict');
const fs = require('node:fs/promises');
const path = require('node:path');
const { createHash } = require('node:crypto');

async function main() {
  const [, , url, out] = process.argv;
  assert(['localhost', '127.0.0.1'].includes(new URL(url).hostname));
  if (out) await fs.mkdir(out, {recursive: true});
  const browser = await chromium.launch({headless: true, executablePath: chromium.executablePath()});
  try {
    const page = await browser.newPage({viewport: {width: 1360, height: 1060}});
    const errors = [], requests = [], results = {}, png = {};
    page.on('pageerror', error => errors.push(error.message));
    page.on('request', request => {
      if (request.url().includes('/api/scene-lab/decode/')) requests.push(request.url());
    });
    const ready = () => page.waitForFunction(() => document.querySelector('#latency').textContent.startsWith('Rendered'));
    const frame = async () => createHash('sha256')
      .update(await page.locator('#scene-canvas').evaluate(c => c.toDataURL())).digest('hex');
    const choose = codec => page.selectOption('#preview-mode', codec);
    const checkGeometry = async expected => {
      await ready();
      assert.equal(await page.inputValue('#preview-mode'), 'geometry');
      assert.equal(await page.textContent('#stage-mode'), 'Procedural preview');
      assert.equal(await frame(), expected);
    };
    // Keep the same response blob the canvas receives. Some browser builds
    // discard binary fetch bodies before the debugging protocol reads them.
    await page.addInitScript(() => {
      const decode = window.createImageBitmap;
      window.createImageBitmap = function (source, ...args) {
        if (source instanceof Blob) window.lastDecode = source;
        return decode.call(this, source, ...args);
      };
    });
    await page.goto(new URL('/scene-lab#v1/52/88/78/12/45', url).href);
    await ready();
    const initial = await frame();
    for (const codec of ['qwen', 'ideogram']) {
      const [download] = await Promise.all([page.waitForEvent('download'), page.click('#export-' + codec)]);
      const bytes = await fs.readFile(await download.path());
      assert.equal(bytes.length, codec === 'qwen' ? 36864 : 73728);
      if (out) await fs.writeFile(path.join(out, 'export-' + codec + '.f32'), bytes);
      await choose(codec);
      assert.equal(await frame(), initial);
      const [res] = await Promise.all([
        page.waitForResponse('**/api/scene-lab/decode/' + codec, {timeout: 120000}),
        page.click('#inspect-latent')
      ]);
      assert.equal(res.status(), 200);
      assert.equal(res.headers()['content-type'], 'image/png');
      await page.waitForFunction(name => document.querySelector('#stage-mode').textContent.toLowerCase() === name + ' latent decode', codec);
      png[codec] = Buffer.from(await page.evaluate(async () => Array.from(new Uint8Array(await window.lastDecode.arrayBuffer()))));
      assert.equal(png[codec].length, Number(res.headers()['content-length']));
      assert.equal(png[codec].readUInt32BE(16), 192);
      assert.equal(png[codec].readUInt32BE(20), 192);
      assert(await page.isDisabled('#inspect-latent'));
      const hash = await frame();
      assert.notEqual(hash, initial);
      results[codec] = {ms: Number(res.headers()['x-scene-ms']), hash};
      if (out) {
        await fs.writeFile(path.join(out, 'native-' + codec + '.png'), png[codec]);
        await page.screenshot({path: path.join(out, 'inspection-' + codec + '.png'), fullPage: true});
      }
    }
    assert.notEqual(results.qwen.hash, results.ideogram.hash);
    for (const codec of ['qwen', 'ideogram']) {
      await choose(codec);
      assert.equal(await frame(), results[codec].hash);
      assert.match(await page.textContent('#native-status'), /Cached/);
    }
    assert.equal(requests.length, 2);
    await page.setViewportSize({width: 375, height: 820});
    assert(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth));
    if (out) await page.screenshot({path: path.join(out, 'inspection-mobile.png'), fullPage: true});
    await page.setViewportSize({width: 1360, height: 1060});
    await choose('geometry');
    await checkGeometry(initial);
    await choose('qwen');
    await page.click('[data-preset="edge"]');
    await ready();
    const moved = await frame();
    assert.notEqual(moved, initial);
    await checkGeometry(moved);
    await page.click('#undo');
    await checkGeometry(initial);
    await choose('qwen');
    assert(await page.isEnabled('#inspect-latent'));

    // Delay the PNG until after the pose changes. Wait for the actual bitmap
    // close so that a slow browser cannot pass by checking the canvas too early.
    await page.evaluate(() => {
      const close = ImageBitmap.prototype.close;
      ImageBitmap.prototype.close = function () {
        close.call(this);
        window.discarded = true;
      };
    });
    let release;
    const gate = new Promise(resolve => { release = resolve; });
    const endpoint = '**/api/scene-lab/decode/qwen';
    await page.route(endpoint, async route => {
      await gate;
      await route.fulfill({status: 200, contentType: 'image/png', body: png.qwen});
    }, {times: 1});
    await Promise.all([page.waitForRequest(endpoint), page.click('#inspect-latent')]);
    await page.click('#redo');
    await checkGeometry(moved);
    release();
    await page.waitForFunction(() => window.discarded === true);
    await checkGeometry(moved);
    await choose('qwen');
    assert(await page.isEnabled('#inspect-latent'));
    await page.route(endpoint, route => route.fulfill({status: 503}), {times: 1});
    await page.click('#inspect-latent');
    await page.waitForFunction(() => document.querySelector('#native-status').textContent.includes('503'));
    assert.equal(await frame(), moved);
    assert(await page.isEnabled('#inspect-latent'));
    assert.deepEqual(errors, []);
    console.log(JSON.stringify({results, nativeRequests: 2, cache: 'ok', stale: 'discarded', failure: 'retryable'}));
  } finally {
    await browser.close();
  }
}
main().catch(error => { console.error(error); process.exitCode = 1; });
