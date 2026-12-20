#!/usr/bin/env node
// Run against a local Studio with the cutout bank and native decoders loaded.
'use strict';
const { chromium } = require('playwright-core');
const assert = require('node:assert/strict');
const fs = require('node:fs/promises');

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
    const pose = async id => {
      await select(id);
      return page.evaluate(() => ({
        x: Number(document.querySelector('#x').value),
        y: Number(document.querySelector('#y').value),
        z: document.querySelector('#z-value').textContent === 'Front' ? 2 : 1
      }));
    };
    await page.goto(new URL('/scene-lab/memory', url).href);
    await ready();
    assert.equal(await page.locator('#assembly').inputValue(), 'cutout', 'real cutout bank must be active');
    assert.equal(await page.locator('#background').inputValue(), 'slate');

    const base = codec => '/api/scene-lab/memory/' + codec + '/';
    const get = async path => {
      const r = await page.request.get(new URL(path, url).href);
      assert.equal(r.status(), 200, path);
      return r.body();
    };
    const png = bytes => {
      assert.equal(bytes.subarray(0, 8).toString('hex'), '89504e470d0a1a0a');
      return [bytes.readUInt32BE(16), bytes.readUInt32BE(20)];
    };
    const frame = () => page.locator('#memory-canvas').evaluate(c => c.toDataURL());
    const latent = async (codec, background, cover) => {
      const state = {ninja: await pose('ninja'), box: await pose('box'), background, cover};
      const r = await page.request.post(new URL(base(codec) + 'cutout-latent', url).href, {data: state});
      assert.equal(r.status(), 200, 'cutout latent');
      const bytes = await r.body();
      assert.equal(bytes.subarray(0, 4).toString('ascii'), 'SLM1');
      assert.equal(bytes.length, 8 + (1024 + 3 * 144) * (codec === 'qwen' ? 64 : 128) * 4 + 512 * 512 * 4);
      return bytes;
    };
    const download = async (codec, id) => {
      await select(id);
      const [file] = await Promise.all([page.waitForEvent('download'), page.click('#export-object')]);
      assert.equal(file.suggestedFilename(), codec + '-' + id + '-cutout.f32');
      const bytes = await fs.readFile(await file.path());
      assert.equal(bytes.length, 144 * (codec === 'qwen' ? 64 : 128) * 4);
      return bytes;
    };
    const downloadScene = async codec => {
      const [file] = await Promise.all([page.waitForEvent('download'), page.click('#export-scene')]);
      assert.equal(file.suggestedFilename(), codec + '-cutout-scene.slm');
      return fs.readFile(await file.path());
    };
    const native = async (codec, cover = 'none') => {
      const expected = {ninja: await pose('ninja'), box: await pose('box'), background: 'slate', cover};
      const [response] = await Promise.all([
        page.waitForResponse(r => r.url().endsWith(base(codec) + 'cutout-decode') && r.request().method() === 'POST', {timeout: 180000}),
        page.click('#decode')
      ]);
      assert.equal(response.status(), 200);
      assert.deepEqual(response.request().postDataJSON(), expected, 'native request must use current scene');
      await page.waitForFunction(() => !document.querySelector('#native-image').hidden);
      return page.locator('#native-image').evaluate(async img => {
        await img.decode();
        const c = document.createElement('canvas');
        c.width = img.naturalWidth; c.height = img.naturalHeight;
        c.getContext('2d').drawImage(img, 0, 0);
        return c.toDataURL();
      });
    };
    for (const codec of ['qwen', 'ideogram']) {
      await page.selectOption('#codec', codec);
      await page.selectOption('#assembly', 'cutout');
      await page.selectOption('#background', 'slate');
      await page.click('#reset');
      await ready();
      const capability = await page.request.get(new URL(base(codec) + 'background.png', url).href);
      assert.equal(capability.headers()['x-scene-cutout'], '1', 'bank capability header');
      for (const asset of ['slate', 'sand', 'ninja-cutout', 'box-cutout', 'shutter']) {
        const size = png(await get(base(codec) + asset + '.png'));
        assert.deepEqual(size, asset === 'slate' || asset === 'sand' ? [512, 512] : [192, 192], asset);
      }
      const original = await frame();
      const p = {ninja: await pose('ninja'), box: await pose('box')};
      const originalLatent = await latent(codec, 'slate', 'none');
      assert.deepEqual(await downloadScene(codec), originalLatent, 'scene download must match portable export');
      const objects = {};
      for (const id of ['ninja', 'box']) {
        objects[id] = await download(codec, id);
        assert.deepEqual(objects[id], await get(base(codec) + id + '-cutout.f32'));
      }
      assert(!objects.ninja.equals(objects.box));
      // Find an opaque pixel in the actual cutout so pointer hit testing is exercised.
      const hit = await page.evaluate(async ({path, p}) => {
        const im = await createImageBitmap(await (await fetch(path)).blob());
        const c = document.createElement('canvas'); c.width = c.height = 192;
        const ctx = c.getContext('2d'); ctx.drawImage(im, 0, 0);
        const a = ctx.getImageData(0, 0, 192, 192).data;
        if (!a.some((v, i) => i % 4 === 3 && v === 0)) throw Error('Cutout has no transparent pixels');
        for (let y = 48; y < 144; y++) for (let x = 48; x < 144; x++) {
          if (a[(y * 192 + x) * 4 + 3] > 240) return {x: p.x * 16 + x, y: p.y * 16 + y};
        }
        throw Error('No opaque hit pixel');
      }, {path: base(codec) + 'ninja-cutout.png', p: p.ninja});
      const canvas = page.locator('#memory-canvas');
      await canvas.scrollIntoViewIfNeeded();
      const rect = await canvas.boundingBox();
      const xy = (x, y) => ({x: rect.x + rect.width * x / 512, y: rect.y + rect.height * y / 512});
      const start = xy(hit.x, hit.y), end = xy(hit.x + 32, hit.y + 16);
      await page.mouse.move(start.x, start.y); await page.mouse.down();
      await page.mouse.move(end.x, end.y, {steps: 8}); await page.mouse.up();
      assert.deepEqual(await pose('ninja'), {...p.ninja, x: p.ninja.x + 2, y: p.ninja.y + 1});
      assert.deepEqual(await pose('box'), p.box);
      assert.notEqual(await frame(), original);
      await page.click('#undo');
      assert.equal(await frame(), original);
      await page.selectOption('#background', 'sand');
      const sand = await frame();
      assert.notEqual(sand, original);
      assert(!(await latent(codec, 'sand', 'none')).equals(originalLatent));
      await page.click('#undo'); // Background must participate in history.
      assert.equal(await frame(), original);
      await page.click('#redo'); assert.equal(await frame(), sand);
      await page.click('#undo'); assert.equal(await frame(), original);
      await select('ninja');
      const beforeNative = await native(codec);
      for (const id of ['ninja', 'box']) {
        await select(id); await page.click('#cover');
        assert.deepEqual(await pose('ninja'), p.ninja);
        assert.deepEqual(await pose('box'), p.box);
        const covered = await frame();
        assert.notEqual(covered, original);
        assert(!(await latent(codec, 'slate', id)).equals(originalLatent));
        assert.deepEqual(await download(codec, id), objects[id]);
        if (id === 'ninja') assert.notEqual(await native(codec, id), beforeNative, 'native shutter must change output');
        await page.click('#reveal'); assert.equal(await frame(), original);
        await page.click('#undo'); assert.equal(await frame(), covered);
        await page.click('#redo'); assert.equal(await frame(), original);
      }
      assert.deepEqual(await latent(codec, 'slate', 'none'), originalLatent);
      assert.equal(await page.locator('#native-image').isHidden(), true);
      // Hold a genuine native response until a later edit and undo invalidate it.
      if (codec === 'qwen') {
        let release, arrived;
        const gate = new Promise(resolve => { release = resolve; });
        const fetched = new Promise(resolve => { arrived = resolve; });
        const pattern = '**/qwen/cutout-decode';
        await page.route(pattern, async route => {
          const response = await route.fetch({timeout: 180000});
          arrived(); await gate; await route.fulfill({response});
        });
        try {
          await page.click('#decode');
          await fetched;
          await select('ninja'); await page.click('#cover'); await page.click('#undo');
        } finally { release(); }
        await page.waitForFunction(() => !document.querySelector('#decode').disabled, null, {timeout: 180000});
        assert(await page.locator('#native-image').isHidden(), 'late response must not repaint restored scene');
        await page.unroute(pattern);
        assert.equal(await native(codec), beforeNative, 'restored native output must match');
      }
      await page.selectOption('#assembly', 'context');
      assert.equal(await page.locator('#assembly').inputValue(), 'context');
      await page.selectOption('#assembly', 'cutout');
    }
    await page.setViewportSize({width: 375, height: 820});
    assert(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth), 'mobile overflow');
    for (const selector of ['#background', '#cover', '#reveal', '#undo', '#redo', '#decode']) {
      const control = page.locator(selector);
      await control.scrollIntoViewIfNeeded();
      assert(await control.isVisible(), selector);
      const box = await control.boundingBox();
      assert(box && box.width > 0 && box.x >= 0 && box.x + box.width <= 375, selector);
    }
    assert.deepEqual(errors, []);
    console.log(JSON.stringify({codecs: ['qwen', 'ideogram'], cutout: 'drag, history, shutter, latent and native decode', staleDecode: 'rejected', mobile: 'controls fit'}));
  } finally { await browser.close(); }
}
main().catch(e => { console.error(e); process.exitCode = 1; });
