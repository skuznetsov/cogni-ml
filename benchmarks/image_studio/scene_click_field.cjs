// Browser smoke and prediction parity for both offline click galleries.
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const { pathToFileURL } = require("node:url");
const { chromium } = require("playwright");

async function check(browser, dir, adapt) {
  const page = await browser.newPage({
    viewport: { width: 1130, height: 1030 },
  });
  const read = (name) => fs.readFileSync(path.join(dir, name), "utf8");
  const queries = JSON.parse(read("requests.json"));
  const native = read("native.log")
    .trim()
    .split("\n")
    .map((line) => JSON.parse(line));
  const errors = [];
  page.on("pageerror", (e) => errors.push(e.message));
  await page.goto(pathToFileURL(path.join(dir, "click-gallery.html")).href);
  assert.equal(await page.locator("#frame").inputValue(), "ninja22_052");
  const check = await page.evaluate(
    async ({ queries, native, adapt }) => {
      let max = 0,
        n = 0;
      if (rows.length !== queries.length) throw Error("missing frames");
      for (const [i, q] of queries.entries()) {
        const r = rows[i];
        if (r.id !== q.id || native[i].id !== q.id || !!r.before !== adapt)
          throw Error(q.id);
        $("frame").value = base(r.id);
        $("orientation").value = r.id.endsWith("_flip") ? "flip" : "normal";
        selectRow();
        await Promise.all([...document.images].map((img) => img.decode()));
        if (row.id !== q.id || $("photo").naturalWidth !== 256)
          throw Error("wrong image");
        for (const [j, xy] of q.clicks.entries()) {
          const p = window.predictArm(r.field, xy).flat();
          const expected = native[i].points[j].flat();
          max = Math.max(max, ...p.map((v, k) => Math.abs(v - expected[k])));
          n++;
        }
      }
      return { max, n };
    },
    { queries, native, adapt },
  );
  assert(check.max < 1e-8);
  await page.selectOption("#frame", "ninja22_052");
  await page.selectOption("#orientation", "normal");
  const hand = page.locator("#presets button");
  assert.equal(await hand.count(), 2);
  const points = (sel) =>
    page
      .locator(sel + " polyline")
      .first()
      .getAttribute("points");
  const left = await points("#overlay"),
    right = await points("#global");
  await hand.nth(1).click();
  assert.notEqual(await points("#overlay"), left);
  assert.equal((await points("#global")) === right, !adapt);
  await page.screenshot({
    path: path.join(dir, "preview.png"),
    fullPage: true,
  });
  const before = await points("#overlay");
  await page.click("#marks");
  assert.equal(await points("#overlay"), before);
  await page.click("#reset");
  assert.equal(await points("#overlay"), left);
  const box = await page.locator("#interactive").boundingBox();
  await page.mouse.move(box.x + 20, box.y + 20);
  await page.mouse.down();
  await page.mouse.move(box.x + 45, box.y + 45, { steps: 4 });
  await page.mouse.up();
  assert.equal(await page.textContent("#scope"), "Out of scope");
  const drag = await points("#overlay");
  await page.locator("#interactive").press("ArrowRight");
  assert.notEqual(await points("#overlay"), drag);
  await page.click("#marks");
  await page.selectOption("#frame", "ninja22_048");
  await page.selectOption("#orientation", "flip");
  await page.waitForFunction(() =>
    [...document.images].every((i) => i.complete && i.naturalWidth),
  );
  await page.screenshot({ path: path.join(dir, "mirror.png"), fullPage: true });
  assert.deepEqual(errors, []);
  console.log({ adapt, ...check });
  await page.close();
}
(async () => {
  const root = process.argv[2];
  const browser = await chromium.launch({ headless: true });
  try {
    await check(browser, root, false);
    await check(browser, path.join(root, "calibration"), true);
  } finally {
    await browser.close();
  }
})().catch((e) => {
  console.error(e);
  process.exitCode = 1;
});
