// Browser parity and interaction checks for the offline torso gallery.
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const { pathToFileURL } = require("node:url");
const { chromium } = require("playwright");

(async () => {
  const root = process.argv[2];
  if (!root) throw Error("Usage: node scene_torso.cjs ROOT");
  const read = (name) => fs.readFileSync(path.join(root, name), "utf8");
  const queries = JSON.parse(read("requests.json"));
  const native = read("native.log").trim().split("\n").map(JSON.parse);
  const browser = await chromium.launch({ headless: true });
  try {
    const page = await browser.newPage({
      viewport: { width: 1140, height: 1030 },
    });
    const errors = [];
    page.on("pageerror", (e) => errors.push(e.message));
    await page.goto(
      pathToFileURL(path.resolve(root, "torso-gallery.html")).href,
    );
    assert.equal(await page.locator("#frame").inputValue(), "ninja22_052");
    const result = await page.evaluate(
      async ({ queries, native }) => {
        let max = 0,
          n = 0;
        if (rows.length !== queries.length || native.length !== queries.length)
          throw Error("Frame count mismatch");
        for (const [i, q] of queries.entries()) {
          const r = rows[i];
          if (r.id !== q.id || native[i].id !== q.id)
            throw Error("ID mismatch: " + q.id);
          $("frame").value = base(r.id);
          $("orientation").value = r.id.endsWith("_flip") ? "flip" : "normal";
          selectRow();
          await Promise.all([...document.images].map((img) => img.decode()));
          if (row.id !== q.id || $("photo").naturalWidth !== 256)
            throw Error("Image mismatch");
          if (native[i].points.length !== q.clicks.length)
            throw Error("Point count mismatch");
          for (const [j, xy] of q.clicks.entries()) {
            const p = window.predictTorso(r, xy).flat();
            const expected = native[i].points[j].flat();
            if (p.length !== 6 || expected.length !== 6)
              throw Error("Invalid point shape");
            const error = Math.max(
              ...p.map((v, k) => Math.abs(v - expected[k])),
            );
            if (!Number.isFinite(error)) throw Error("Nonfinite parity error");
            max = Math.max(max, error);
            n++;
          }
        }
        return { max, n };
      },
      { queries, native },
    );
    assert.ok(result.n > 0 && result.max < 1e-8, JSON.stringify(result));
    await page.selectOption("#frame", "ninja22_052");
    await page.selectOption("#orientation", "normal");
    const preview = await page.evaluate(
      async ({ queries }) => {
        const clicks = queries.find((q) => q.id === row.id)?.clicks;
        if (!clicks?.length)
          throw Error("No preview clicks for selected frame");
        return {
          adapt: !!data.adapt,
          frame: row.id,
          ...(await window.measureTorsoPreview(clicks)),
        };
      },
      { queries },
    );
    fs.writeFileSync(
      path.join(root, "browser.json"),
      JSON.stringify(
        {
          parity: { count: result.n, maxError: result.max },
          preview,
        },
        null,
        2,
      ) + "\n",
    );
    await page.selectOption("#frame", "ninja22_052");
    await page.selectOption("#orientation", "normal");
    const points = (sel) =>
      page
        .locator(sel + " polyline")
        .first()
        .getAttribute("points");
    const left = await points("#overlay"),
      right = await points("#global");
    await page.locator("#presets button").nth(1).click();
    assert.notEqual(await points("#overlay"), left);
    assert.notEqual(await points("#global"), right);
    await page.screenshot({
      path: path.join(root, "preview.png"),
      fullPage: true,
    });
    await page.click("#marks");
    assert.equal(
      await page.locator("#marks").getAttribute("aria-pressed"),
      "false",
    );
    await page.click("#reset");
    assert.equal(await points("#overlay"), left);
    const box = await page.locator("#interactive").boundingBox();
    await page.mouse.move(box.x + 20, box.y + 20);
    await page.mouse.down();
    await page.mouse.move(box.x + 45, box.y + 45, { steps: 4 });
    await page.mouse.up();
    assert.equal(await page.textContent("#scope"), "Out of scope");
    const before = await points("#overlay");
    await page.locator("#interactive").press("ArrowRight");
    assert.notEqual(await points("#overlay"), before);
    await page.click("#marks");
    await page.selectOption("#frame", "ninja22_048");
    await page.selectOption("#orientation", "flip");
    await page.waitForFunction(() =>
      [...document.images].every((i) => i.complete && i.naturalWidth),
    );
    if (!preview.adapt) {
      for (const [id, name] of [
        ["ninja22_082", "both"],
        ["ninja22_062", "ambiguous"],
      ]) {
        await page.goto(
          pathToFileURL(path.resolve(root, "torso-gallery.html")).href +
            "#" +
            id,
        );
        await page.reload();
        assert.equal(await page.locator("#frame").inputValue(), id);
        await page.evaluate(async () =>
          Promise.all([...document.images].map((img) => img.decode())),
        );
        await page.getByRole("button", { name: "Both hands" }).click();
        for (const id of ["#overlay", "#global"])
          assert.equal(await page.locator(id + " polyline").count(), 4);
        assert.equal(await page.locator("#errors tr").count(), 8);
        if (name === "ambiguous")
          assert.match(
            await page.textContent("#uncertain"),
            /Close call.*same shoulder/,
          );
        await page.screenshot({
          path: path.join(root, name + ".png"),
          fullPage: true,
        });
      }
    }
    assert.deepEqual(errors, []);
    console.log(result);
  } finally {
    await browser.close();
  }
})().catch((e) => {
  console.error(e);
  process.exitCode = 1;
});
