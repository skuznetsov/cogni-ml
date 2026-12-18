#!/usr/bin/env node
// Measure the first Chrome frame containing the hover tint, not just fetch or canvas writes.
'use strict';
const { chromium } = require('playwright');
const assert = require('node:assert/strict');

async function measure() {
  const [url, count = '20', points = '[[245,352],[224,163],[83,176],[391,156]]', steps = '1'] = process.argv.slice(2);
  const targets = JSON.parse(points);
  assert(['localhost', '127.0.0.1'].includes(new URL(url).hostname));
  assert(Number.isInteger(+steps) && +steps > 0);
  assert(Number.isInteger(+count) && +count > 0 && targets.length > 1);
  const browser = await chromium.launch({channel: 'chrome', headless: true});
  try {
    const page = await browser.newPage({viewport: {width: 1350, height: 968}, deviceScaleFactor: 1});
    const errors = [];
    page.on('pageerror', error => errors.push(error.message));
    await page.goto(url);
    await page.click('#drag-open');
    assert(await page.isChecked('#drag-sam'));
    const box = await page.locator('#drag-overlay').boundingBox();
    const size = await page.evaluate(() => {
      const canvas = document.querySelector('#drag-overlay');
      const ctx = canvas.getContext('2d');
      canvas.addEventListener('pointermove', e => {
        const rect = canvas.getBoundingClientRect();
        window.sample = {
          x: Math.floor((e.clientX - rect.left) * canvas.width / rect.width),
          y: Math.floor((e.clientY - rect.top) * canvas.height / rect.height),
          start: performance.timeOrigin + e.timeStamp
        };
      }, true);
      const write = ctx.putImageData.bind(ctx);
      ctx.putImageData = (data, ...args) => {
        write(data, ...args);
        const s = window.sample;
        if (!s || s.draw) return;
        const index = (s.y * canvas.width + s.x) * 4;
        if (!data.data[index + 3]) return;
        s.draw = performance.timeOrigin + performance.now();
        // Keep the submitted tint for verification after the measured frame.
        s.tint = Array.from(data.data.slice(index, index + 4));
      };
      return {width: canvas.width, height: canvas.height};
    });
    const client = await page.context().newCDPSession(page);
    const frames = [];
    client.on('Page.screencastFrame', ({data, metadata, sessionId}) => {
      frames.push({png: data, at: metadata.timestamp * 1000});
      void client.send('Page.screencastFrameAck', {sessionId}).catch(() => {});
    });
    await client.send('Page.startScreencast', {format: 'png', everyNthFrame: 1});
    const rows = [];
    for (let i = 0; i <= +count; i++) {
      const [x, y] = targets[i % targets.length];
      const cx = box.x + (x + 0.5) * box.width / size.width;
      const cy = box.y + (y + 0.5) * box.height / size.height;
      frames.length = 0;
      await page.evaluate(() => { window.sample = null; });
      const response = page.waitForResponse(r => {
        if (!r.url().endsWith('/segment')) return false;
        const [p] = r.request().postDataJSON().points;
        return p.x === x && p.y === y;
      }, {timeout: 95000});
      await page.mouse.move(cx, cy, {steps: i ? +steps : 1});
      const mask = await response;
      assert.equal(mask.status(), 200);
      const [point] = mask.request().postDataJSON().points;
      assert.deepEqual(point, {x, y, label: 1});
      await page.waitForFunction(() => window.sample?.draw, null, {timeout: 3000});
      // Wait for PNG delivery outside the interval. Use Chrome's frame clock.
      await page.waitForTimeout(180);
      const result = await page.evaluate(async ({frames, cx, cy}) => {
        const {x, y, start, draw, tint} = window.sample;
        const source = document.querySelector('#drag-photo').getContext('2d').getImageData(x, y, 1, 1).data;
        const expected = tint.slice(0, 3).map((v, i) => source[i] + (v - source[i]) * tint[3] / 255);
        const delta = pixel => Math.max(...expected.map((v, i) => Math.abs(v - pixel[i])));
        const canvas = document.createElement('canvas');
        canvas.width = canvas.height = 1;
        const ctx = canvas.getContext('2d', {willReadFrequently: true});
        if (delta(source) < 10) throw Error('Pick a point where the tint contrasts with the source');
        for (const {png, at} of frames) {
          if (at < draw - 1) continue;
          const image = await createImageBitmap(new Blob([Uint8Array.from(atob(png), c => c.charCodeAt(0))], {type: 'image/png'}));
          ctx.drawImage(image, Math.floor(cx), Math.floor(cy), 1, 1, 0, 0, 1, 1);
          image.close();
          const pixel = ctx.getImageData(0, 0, 1, 1).data;
          if (delta(pixel) <= 5) return {x, y, canvas_ms: draw - start, frame_ms: at - start};
        }
        throw Error('No captured frame matched the expected mask pixel at ' + [x, y]);
      }, {frames, cx, cy});
      rows.push(result);
      console.error(i, x, y, result.canvas_ms.toFixed(1), result.frame_ms.toFixed(1));
    }
    await client.send('Page.stopScreencast');
    assert.deepEqual(errors, []);
    const summary = key => {
      const ms = rows.slice(1).map(row => row[key]).sort((a, b) => a - b);
      const mid = Math.floor(ms.length / 2);
      return {first: rows[0][key], n: ms.length, median: (ms[mid] + ms[ms.length - 1 - mid]) / 2,
        p95: ms[Math.ceil(0.95 * ms.length) - 1], min: ms[0], max: ms.at(-1)};
    };
    console.log(JSON.stringify({chrome: browser.version(), size, steps: +steps, canvas_ms: summary('canvas_ms'),
      frame_ms: summary('frame_ms'), rows}, null, 2));
  } finally {
    await browser.close();
  }
}

measure().catch(error => { console.error(error); process.exitCode = 1; });
