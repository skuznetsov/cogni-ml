#!/usr/bin/env node
// Run against a local Studio. Add --decode for native VAE calls.
// An optional second positional argument saves screenshots.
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
    const ready = () => page.waitForFunction(() =>
      document.querySelector('#layout-status').textContent.endsWith('Ready'));
    const frame = async () => {
      await ready();
      return page.locator('#memory-canvas').evaluate(canvas => canvas.toDataURL());
    };
    const select = async id => {
      await page.click('[data-object="' + id + '"]');
      assert.equal(await page.locator('[data-object="' + id + '"]').getAttribute('aria-pressed'), 'true');
    };
    const position = () => page.evaluate(() => ({
      x: Number(document.querySelector('#x').value),
      y: Number(document.querySelector('#y').value),
      z: document.querySelector('#z-value').textContent === 'Front' ? 2 : 1
    }));
    const object = async id => { await select(id); return position(); };
    const visibility = () => page.locator('#visibility').textContent();
    const point = async (x, y) => {
      const canvas = page.locator('#memory-canvas');
      await canvas.scrollIntoViewIfNeeded();
      const box = await canvas.boundingBox();
      assert(box);
      return {x: box.x + box.width * x / 32, y: box.y + box.height * y / 32};
    };
    const screenshot = async name => {
      if (out) await page.screenshot({path: path.join(out, name + '.png'), fullPage: true});
    };
    // Capture actual downloaded bytes and suppress repeated browser downloads.
    await page.addInitScript(() => {
      const create = URL.createObjectURL.bind(URL);
      let current;
      window.blobFor = url => url === current.url && current.blob;
      URL.createObjectURL = blob => {
        current = {url: create(blob), blob};
        return current.url;
      };
      const click = HTMLAnchorElement.prototype.click;
      HTMLAnchorElement.prototype.click = function () {
        if (!this.download || this.href !== current?.url) return click.call(this);
        const name = this.download;
        const reader = new FileReader();
        reader.onload = () => { window.exported = {name, data: reader.result.split(',')[1]}; };
        reader.readAsDataURL(current.blob);
        if (window.saveDownload) return click.call(this);
      };
    });
    const saved = new Set();
    const download = async (codec, kind) => {
      const key = codec + '-' + kind;
      const save = !saved.has(key);
      await page.evaluate(save => { window.saveDownload = save; window.exported = null; }, save);
      const [file] = await Promise.all([
        save ? page.waitForEvent('download') : null,
        page.click(kind.endsWith('scene') ? '#export-scene' :
          kind.endsWith('context') ? '#export-context' : '#export-object')
      ]);
      await page.waitForFunction(() => !!window.exported);
      const result = await page.evaluate(() => window.exported);
      assert.equal(result.name, key + '.f32');
      const bytes = Buffer.from(result.data, 'base64');
      const channels = codec === 'qwen' ? 64 : 128;
      assert.equal(bytes.length, (kind.endsWith('scene') ? 32 * 32 : kind.endsWith('context') ? 20 * 20 : 12 * 12) * channels * 4);
      if (file) {
        assert.deepEqual(await fs.readFile(await file.path()), bytes);
        saved.add(key);
      }
      return bytes;
    };
    const exports = async codec => ({
      ninja: (await select('ninja'), await download(codec, 'ninja')),
      box: (await select('box'), await download(codec, 'box')),
      scene: await download(codec, 'scene')
    });
    await page.goto(new URL('/scene-lab', url).href);
    await page.click('#memory-link');
    await ready();
    // A cutout-capable bank defaults to cutouts. This benchmark exercises the
    // legacy contextual assembly and its original cover semantics.
    if (await page.locator('#assembly option[value="cutout"]').count()) {
      await page.selectOption('#assembly', 'context');
    }
    assert.deepEqual(await object('ninja'), {x: 2, y: 4, z: 1});
    assert.deepEqual(await object('box'), {x: 18, y: 15, z: 2});
    await select('ninja');
    const original = await frame();
    await screenshot('memory-default');
    const originalExports = await exports('qwen');
    assert(!originalExports.ninja.equals(originalExports.box), 'independent memories must differ');
    await select('ninja');
    const start = await point(8, 10);
    const finish = await point(11, 8);
    await page.mouse.move(start.x, start.y);
    await page.mouse.down();
    await page.mouse.move(finish.x, finish.y, {steps: 12});
    await page.mouse.up();
    assert.deepEqual(await position(), {x: 5, y: 2, z: 1});
    const moved = await frame();
    assert.notEqual(moved, original);
    assert.deepEqual(await object('box'), {x: 18, y: 15, z: 2});
    await page.click('#undo');
    assert.equal(await frame(), original);
    assert.deepEqual(await exports('qwen'), originalExports);
    await page.click('#redo');
    assert.equal(await frame(), moved);
    const movedExports = await exports('qwen');
    assert.deepEqual(movedExports.ninja, originalExports.ninja);
    assert.deepEqual(movedExports.box, originalExports.box);
    assert(!movedExports.scene.equals(originalExports.scene));
    await page.click('#undo');
    assert.equal(await frame(), original);

    // Cover each selected memory, reveal it, and verify exact history.
    for (const id of ['ninja', 'box']) {
      await select(id);
      await page.click('#cover');
      assert.match(await visibility(), /Fully occluded/);
      const covered = await frame();
      const coveredScene = await download('qwen', 'scene');
      await screenshot('memory-covered-' + id);
      await page.click('#reveal');
      assert.match(await visibility(), /Fully visible/);
      const revealed = await frame();
      assert.notEqual(revealed, covered);
      await page.click('#undo');
      assert.equal(await frame(), covered);
      assert.match(await visibility(), /Fully occluded/);
      assert.deepEqual(await download('qwen', 'scene'), coveredScene);
      await page.click('#redo');
      assert.equal(await frame(), revealed);
      await page.click('#reset');
      assert.equal(await frame(), original);
    }
    await select('ninja');
    await page.click('#front');
    assert.equal((await position()).z, 2);
    assert.equal((await object('box')).z, 1);
    await page.click('#undo');
    assert.equal(await frame(), original);

    for (const codec of ['qwen', 'ideogram']) {
      await page.selectOption('#codec', codec);
      await ready();
      await page.click('#reset');
      const before = await exports(codec);
      await select('ninja');
      const observation = await download(codec, 'ninja-context');
      await page.selectOption('#assembly', 'raw');
      assert(!before.scene.equals(await download(codec, 'raw-scene')));
      await page.selectOption('#assembly', 'context');
      assert.deepEqual(before.scene, await download(codec, 'scene'));
      if (decode) {
        async function native(stage, action = 'decode') {
          const [response] = await Promise.all([
            page.waitForResponse(r => r.url().endsWith('/memory/' + codec + '/' + action) &&
              r.request().method() === 'POST', {timeout: 180000}),
            page.click('#decode')
          ]);
          assert.equal(response.status(), 200);
          await page.waitForFunction(() => !document.querySelector('#native-image').hidden);
          // Inspect the exact blob used by the visible image. Chromium may
          // stream the fetch directly into a Blob without a CDP response body.
          const data = await page.locator('#native-image').evaluate(async img => {
            await img.decode();
            const blob = window.blobFor(img.src);
            return new Promise(resolve => {
              const reader = new FileReader();
              reader.onload = () => resolve(reader.result.split(',')[1]);
              reader.readAsDataURL(blob);
            });
          });
          const png = Buffer.from(data, 'base64');
          assert.equal(png.length, Number(response.headers()['content-length']));
          assert.equal(png.subarray(0, 8).toString('hex'), '89504e470d0a1a0a');
          assert.equal(png.readUInt32BE(16), 512);
          assert.equal(png.readUInt32BE(20), 512);
          await screenshot('memory-' + codec + '-' + stage);
          return png;
        }
        const initial = await native('initial');
        await page.click('#cover');
        assert(await page.locator('#native-image').isHidden());
        assert.deepEqual(observation, await download(codec, 'ninja-context'));
        assert.deepEqual(before.ninja, await download(codec, 'ninja'));
        const covered = await native('covered');
        assert(!initial.equals(covered), codec + ' decode must respond to changed pose');
        await page.click('#undo');
        assert(await page.locator('#native-image').isHidden());
        assert(initial.equals(await native('restored')), 'Same pose after undo must decode identically');
        await page.selectOption('#assembly', 'raw');
        assert(await page.locator('#native-image').isHidden());
        assert(!initial.equals(await native('raw', 'raw-decode')));
        await page.selectOption('#assembly', 'context');
        // Invalidate an in-flight decode, including when undo brings the pose back.
        await Promise.all([
          page.waitForRequest(r => r.url().endsWith('/' + codec + '/decode')),
          page.click('#decode')
        ]);
        await page.click('#cover');
        await page.click('#undo');
        await page.waitForFunction(() => !document.querySelector('#decode').disabled, null, {timeout: 180000});
        assert(await page.locator('#native-image').isHidden(), 'Stale response repainted the scene');
      } else {
        await page.click('#cover');
        await page.click('#undo');
      }
      assert.deepEqual(await exports(codec), before);
    }
    await page.click('#reset');
    await page.setViewportSize({width: 375, height: 820});
    assert(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth));
    await screenshot('memory-mobile');
    assert.deepEqual(errors, []);
    console.log(JSON.stringify({codecs: ['qwen', 'ideogram'], drag: 'one history entry',
      occlusion: 'both objects', exports: 'independent and exact after undo',
      nativeDecode: decode, mobile: 'no overflow'}));
  } finally {
    await browser.close();
  }
}
main().catch(error => { console.error(error); process.exitCode = 1; });
