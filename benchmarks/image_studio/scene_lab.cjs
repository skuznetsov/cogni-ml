#!/usr/bin/env node
// Exercise the actual Studio including the canvas. Timing stops at the next
// animation frame after a write, not at the physical display scanout.
'use strict';
const { chromium } = require('playwright-core');
const assert = require('node:assert/strict');
const fs = require('node:fs/promises');
const path = require('node:path');
const { createHash } = require('node:crypto');

async function main() {
  const [, , url, out] = process.argv;
  assert(['localhost', '127.0.0.1'].includes(new URL(url).hostname));
  const browser = await chromium.launch({headless: true, executablePath: chromium.executablePath()});
  try {
    const page = await browser.newPage({viewport: {width: 1360, height: 1060}});
    page.setDefaultTimeout(6000);
    const errors = [];
    page.on('pageerror', error => errors.push(error.message));
    await page.addInitScript(() => {
      const put = CanvasRenderingContext2D.prototype.putImageData;
      window.paints = [];
      CanvasRenderingContext2D.prototype.putImageData = function (...args) {
        put.apply(this, args);
        if (this.canvas.id === 'scene-canvas') window.paints.push(performance.now());
      };
    });
    await page.goto(url);
    assert.equal(await page.locator('a[href="/scene-lab"]').count(), 1);
    await page.goto(new URL('/scene-lab#v1/52/88/78/12/45', url).href);
    const ready = () => page.waitForFunction(() => document.querySelector('#latency').textContent.startsWith('Rendered'));
    const frame = async () => {
      await ready();
      return createHash('sha256').update(await page.locator('canvas').evaluate(c => c.toDataURL())).digest('hex');
    };
    const download = async codec => {
      const [file] = await Promise.all([page.waitForEvent('download'), page.click('#export-' + codec)]);
      const bytes = await fs.readFile(await file.path());
      assert.equal(bytes.length, codec === 'qwen' ? 36864 : 73728);
      return bytes;
    };
    const original = await frame();
    if (out) await page.screenshot({path: path.join(out, 'studio.png'), fullPage: true});
    const codecs = [];
    for (const codec of ['qwen', 'ideogram']) {
      if (await page.isEnabled('#export-' + codec)) codecs.push([codec, await download(codec)]);
    }
    const rect = await page.locator('canvas').boundingBox();
    const at = (x, y, steps) => page.mouse.move(rect.x + rect.width * x / 192, rect.y + rect.height * y / 192, {steps});
    await at(52, 88, 1);
    await page.mouse.down();
    const before = await page.evaluate(() => window.paints.length);
    await at(132, 113, 40);
    const during = await page.evaluate(() => window.paints.length) - before;
    await page.mouse.up();
    const dragged = await frame();
    assert.notEqual(original, dragged);
    await page.click('#undo');
    assert.equal(await frame(), original);
    for (const [codec, expected] of codecs) assert.deepEqual(await download(codec), expected);
    await page.click('#redo');
    assert.equal(await frame(), dragged);
    await page.keyboard.press('Control+z');
    assert.equal(await frame(), original);
    await page.click('[data-preset="edge"]');
    assert.notEqual(await frame(), original);
    assert(await page.isDisabled('#redo'));
    if (out) await page.screenshot({path: path.join(out, 'edge.png'), fullPage: true});
    const saved = await frame();
    await page.waitForURL('**/scene-lab#v1/151/90/80/180/45');
    await page.reload();
    assert.equal(await frame(), saved);
    assert(await page.isDisabled('#undo'));
    await page.click('#reset');
    assert.equal(await frame(), original);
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
    await page.setViewportSize({width: 375, height: 812});
    assert(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth));
    if (out) await page.screenshot({path: path.join(out, 'mobile.png'), fullPage: true});
    assert.deepEqual(errors, []);
    console.log(JSON.stringify({exports: codecs.map(c => c[0]), canvas: original, paints_during_40_moves: during,
      n: timings.length, p50_ms: timings[11], p95_ms: timings[22], max_ms: timings[23]}));
    assert(during >= 3, 'continuous drag must repaint before pointerup');
  } finally {
    await browser.close();
  }
}
main().catch(error => { console.error(error); process.exitCode = 1; });
