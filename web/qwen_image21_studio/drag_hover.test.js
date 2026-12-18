'use strict';

const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');
const warp = require('./drag_warp.js');

const source = fs.readFileSync(path.join(__dirname, 'drag_tool.js'), 'utf8');
const w = 40, h = 24;

function maskAt(cx, cy) {
  const mask = new Uint8Array(w * h);
  for (let y = cy - 2; y <= cy + 2; y++) {
    for (let x = cx - 2; x <= cx + 2; x++) {
      if (x >= 0 && x < w && y >= 0 && y < h) mask[y * w + x] = 255;
    }
  }
  return mask;
}

function fixture() {
  const elements = new Map();
  class Element {
    constructor(id) {
      this.id = id;
      this.listeners = new Map();
      this.style = {};
      this.dataset = {};
      this.classList = { toggle() {} };
      this.checked = false;
      this.value = 10;
      this.width = w;
      this.height = h;
      this.capture = new Set();
      this.pixels = null;
      this.ctx = {
        createImageData: (width, height) => new ImageData(new Uint8ClampedArray(width * height * 4), width, height),
        putImageData: data => { this.pixels = data.data.slice(); },
        clearRect: () => { this.pixels = null; },
        beginPath() {}, arc() {}, fill() {}, stroke() {}
      };
    }
    addEventListener(name, fn) {
      if (!this.listeners.has(name)) this.listeners.set(name, []);
      this.listeners.get(name).push(fn);
    }
    emit(name, extra = {}) {
      const event = { type: name, button: 0, isPrimary: true, pointerId: 1,
        pointerType: 'mouse', clientX: 0, clientY: 0, preventDefault() {}, ...extra };
      for (const fn of this.listeners.get(name) || []) fn(event);
    }
    setAttribute() {}
    getContext() { return this.ctx; }
    querySelectorAll() { return []; }
    getBoundingClientRect() { return { left: 0, top: 0, width: w, height: h }; }
    setPointerCapture(id) { this.capture.add(id); }
    hasPointerCapture(id) { return this.capture.has(id); }
    releasePointerCapture(id) { this.capture.delete(id); }
    showModal() {}
    close() {}
    toBlob(callback) { callback({}); }
  }
  function get(id) {
    if (!elements.has(id)) elements.set(id, new Element(id));
    return elements.get(id);
  }
  class ImageData {
    constructor(data, width, height) { this.data = data; this.width = width; this.height = height; }
  }
  const context = vm.createContext({
    document: { getElementById: get }, DragWarp: warp, ImageData
  });
  vm.runInContext(source, context, { filename: 'drag_tool.js' });
  const calls = [];
  let saves = 0;
  const savedMasks = [];
  const segment = points => new Promise((resolve, reject) => {
    calls.push({ points: Array.from(points, p => ({ x: p.x, y: p.y, label: p.label })), resolve, reject });
  });
  const src = new Uint8ClampedArray(w * h * 4);
  for (let i = 0; i < w * h; i++) src.set([i % 256, (i * 7) % 256, 120, 255], i * 4);
  const options = { src, w, h,
    maxPoints: 8, segment, save: async (blob, mask) => { saves++; savedMasks.push(mask); } };
  context.StudioDrag.open(options);
  const overlay = get('drag-overlay');
  function pointer(type, x, y, pointerType = 'mouse') {
    overlay.emit(type, { clientX: x, clientY: y, pointerType });
  }
  function marked(x, y) { return Boolean(overlay.pixels?.[4 * (y * w + x) + 3]); }
  const settle = () => new Promise(resolve => setImmediate(resolve));
  return { get, overlay, pointer, marked, calls, savedMasks, settle, open: () => context.StudioDrag.open(options),
    saves: () => saves };
}

test('latest hover wins while segmentation is in flight', async () => {
  const f = fixture();
  f.pointer('pointermove', 8, 8);
  assert.equal(f.calls.length, 1);
  f.pointer('pointermove', 18, 8);
  f.pointer('pointermove', 28, 8);
  assert.equal(f.calls.length, 1, 'only one segmentation may run at once');
  f.calls[0].resolve(maskAt(8, 8));
  await f.settle();
  assert.equal(f.calls.length, 2);
  assert.equal(f.calls[1].points[0].x, 28);
  assert.equal(f.marked(8, 8), false, 'stale result must not be shown');
  f.calls[1].resolve(maskAt(28, 8));
  await f.settle();
  assert.equal(f.marked(28, 8), true);
  assert.equal(f.saves(), 0);
});

test('leaving clears transient preview and ignores late responses', async () => {
  const f = fixture();
  f.pointer('pointermove', 8, 8);
  assert.equal(f.calls.length, 1);
  f.pointer('pointerleave', 8, 8);
  f.calls[0].resolve(maskAt(8, 8));
  await f.settle();
  assert.equal(f.marked(8, 8), false);
  assert.equal(f.saves(), 0);
});

test('reset and reopen cannot overlap an outstanding segmentation', async () => {
  const f = fixture();
  f.pointer('pointermove', 8, 8);
  assert.equal(f.calls.length, 1);
  f.get('drag-reset').emit('click');
  f.get('drag-cancel').emit('click');
  f.open();
  f.pointer('pointermove', 28, 8);
  assert.equal(f.calls.length, 1, 'old request must settle before the new one starts');
  f.calls[0].resolve(maskAt(8, 8));
  await f.settle();
  assert.equal(f.calls.length, 2);
  f.calls[1].resolve(maskAt(28, 8));
  await f.settle();
  assert.equal(f.marked(8, 8), false);
  assert.equal(f.marked(28, 8), true);
});

test('manual mode and touch hover do not request segmentation', async () => {
  const f = fixture();
  f.get('drag-sam').checked = false;
  f.get('drag-sam').emit('change');
  f.pointer('pointermove', 8, 8);
  await f.settle();
  assert.equal(f.calls.length, 0);
  f.get('drag-sam').checked = true;
  f.get('drag-sam').emit('change');
  f.pointer('pointermove', 8, 8, 'touch');
  await f.settle();
  assert.equal(f.calls.length, 0);
});

test('dragging within a visible preview reuses the mask and requires explicit apply', async () => {
  const f = fixture();
  f.pointer('pointermove', 8, 8);
  assert.equal(f.calls.length, 1);
  f.calls[0].resolve(maskAt(8, 8));
  await f.settle();
  assert.equal(f.marked(8, 8), true);
  f.pointer('pointermove', 9, 8);
  f.pointer('pointermove', 10, 8);
  await f.settle();
  assert.equal(f.calls.length, 1, 'moving inside the preview should reuse it');
  f.pointer('pointerdown', 8, 8);
  f.pointer('pointermove', 14, 8);
  f.pointer('pointerup', 14, 8);
  await f.settle();
  assert.equal(f.calls.length, 1);
  assert.equal(f.saves(), 0);
  f.get('drag-apply').emit('click');
  await f.settle();
  assert.equal(f.saves(), 1);
});

test('pointerdown during an outstanding hover retains the drag gesture', async () => {
  const f = fixture();
  f.pointer('pointermove', 8, 8);
  assert.equal(f.calls.length, 1);
  f.pointer('pointerdown', 8, 8);
  f.pointer('pointermove', 14, 8);
  f.pointer('pointerup', 14, 8);
  f.calls[0].resolve(maskAt(8, 8));
  await f.settle();
  assert.equal(f.calls.length, 1);
  assert.equal(f.saves(), 0);
  assert.equal(f.get('drag-apply').disabled, false, 'completed drag should be applicable');
});

test('a click locks the preview across pointer leave without saving', async () => {
  const f = fixture();
  f.pointer('pointermove', 8, 8);
  f.calls[0].resolve(maskAt(8, 8));
  await f.settle();
  f.pointer('pointerdown', 8, 8);
  f.pointer('pointerup', 8, 8);
  f.pointer('pointerleave', 8, 8);
  await f.settle();
  assert.equal(f.marked(8, 8), true);
  assert.equal(f.calls.length, 1);
  assert.equal(f.saves(), 0);
});

test('turning SAM off invalidates a pending hover response', async () => {
  const f = fixture();
  f.pointer('pointermove', 8, 8);
  assert.equal(f.calls.length, 1);
  f.get('drag-sam').checked = false;
  f.get('drag-sam').emit('change');
  f.calls[0].resolve(maskAt(8, 8));
  await f.settle();
  assert.equal(f.marked(8, 8), false);
  assert.equal(f.calls.length, 1);
});

test('a press at a different point supersedes a pending hover and retains the drag', async () => {
  const f = fixture();
  f.pointer('pointermove', 8, 8);
  assert.equal(f.calls.length, 1);
  f.pointer('pointerdown', 28, 8);
  f.pointer('pointermove', 34, 8);
  f.pointer('pointerup', 34, 8);
  assert.equal(f.calls.length, 1);
  f.calls[0].resolve(maskAt(8, 8));
  await f.settle();
  assert.equal(f.calls.length, 2);
  assert.equal(f.calls[1].points[0].x, 28);
  assert.equal(f.marked(8, 8), false);
  f.calls[1].resolve(maskAt(28, 8));
  await f.settle();
  assert.equal(f.get('drag-apply').disabled, false);
  assert.equal(f.saves(), 0);
  f.get('drag-apply').emit('click');
  await f.settle();
  assert.equal(f.saves(), 1);
  assert.equal(f.savedMasks[0][8 * w + 34], 255);
  assert.equal(f.savedMasks[0][8 * w + 8], 0);
});

test('hover clears on exit and recovers from failures and unusable masks', async () => {
  const f = fixture();
  f.pointer('pointermove', 8, 8);
  f.calls[0].reject(new Error('Busy'));
  await f.settle();
  assert.equal(f.marked(8, 8), false);
  f.pointer('pointermove', 9, 8);
  f.calls[1].resolve(new Uint8Array(w * h).fill(255));
  await f.settle();
  assert.equal(f.marked(9, 8), false);
  f.pointer('pointermove', 10, 8);
  f.calls[2].resolve(maskAt(10, 8));
  await f.settle();
  assert.equal(f.marked(10, 8), true);
  f.pointer('pointerleave', 10, 8);
  assert.equal(f.marked(10, 8), false);
  assert.equal(f.get('drag-apply').disabled, true);
  assert.equal(f.saves(), 0);
});
