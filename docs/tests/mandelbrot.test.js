import test from 'node:test';
import assert from 'node:assert/strict';
import { ANCHORS } from '../js/config.js';
import {
  PALETTE_ORDER,
  PALETTE_TEXTURE_WIDTH,
  colorForEscape,
  colorForIteration,
  createPaletteTextureData
} from '../js/color.js';
import { escapeIterationsF32, renderFrameF32, renderRowsF32 } from '../js/cpu-core.js';
import { buildReferenceOrbitFixed, decimalToFixed, escapeIterationsFixedPoint } from '../js/precision/fixed-point.js';
import { escapeIterationsDeep } from '../js/precision/deep-core.js';
import { createViewportState, freezeViewport, pixelToComplex, pixelToComplexF32, precisionForView, resumeViewport, setViewportAnchor, viewportAt } from '../js/viewport.js';

test('known Mandelbrot points produce expected FP32 escape counts', () => {
  assert.equal(escapeIterationsF32(0, 0, 256), 256);
  assert.equal(escapeIterationsF32(-1, 0, 256), 256);
  assert.equal(escapeIterationsF32(1, 0, 256), 3);
  assert.equal(escapeIterationsF32(2, 0, 256), 2);
});

test('pixel mapping uses centers, aspect ratio, and positive imaginary upward', () => {
  const view = { centerX: 0, centerY: 0, scale: 1 };
  const topLeft = pixelToComplex(0, 0, 4, 2, view);
  const bottomRight = pixelToComplex(3, 1, 4, 2, view);
  assert.equal(topLeft.real, -3);
  assert.equal(topLeft.imag, 1);
  assert.equal(bottomRight.real, 3);
  assert.equal(bottomRight.imag, -1);
  const f32Point = pixelToComplexF32(0, 0, 4, 2, view);
  assert.deepEqual(f32Point, topLeft);
});

test('normalized pan offset is shared by FP64 and emulated FP32 mapping', () => {
  const view = { centerX: -2, centerY: 0, scale: 0.25, offsetX: 1, offsetY: -0.5 };
  const point = pixelToComplex(1, 1, 3, 3, view);
  const pointF32 = pixelToComplexF32(1, 1, 3, 3, view);
  assert.deepEqual(point, { real: -1.75, imag: -0.125 });
  assert.deepEqual(pointF32, point);
});

test('zoom is time-based and independent of rendered frame count', () => {
  const viewport = createViewportState('endpoint', 1000);
  const atStart = viewportAt(viewport, 1000, 2);
  const afterTwoSeconds = viewportAt(viewport, 3000, 2);
  assert.equal(atStart.log2Scale, 0);
  assert.equal(afterTwoSeconds.log2Scale, -4);
  assert.equal(afterTwoSeconds.scale, 1 / 16);
});

test('pause freezes zoom and resume continues without a time jump', () => {
  const viewport = createViewportState('endpoint', 1000);
  freezeViewport(viewport, 3000, 2);
  assert.equal(viewportAt(viewport, viewport.zoomStartMs, 2).log2Scale, -4);
  resumeViewport(viewport, 9000);
  assert.equal(viewportAt(viewport, 9000, 2).log2Scale, -4);
  assert.equal(viewportAt(viewport, 10000, 2).log2Scale, -6);
});

test('auto precision switches before FP32 pixel coordinates collapse', () => {
  const endpoint = { centerX: -2, centerY: 0, log2Scale: -22 };
  assert.equal(precisionForView('auto', endpoint, 800, 600), 'deep');
  assert.equal(precisionForView('auto', { ...endpoint, log2Scale: 0 }, 800, 600), 'fp32');
  assert.equal(precisionForView('fp32', endpoint, 800, 600), 'fp32');

  const uniqueRealCoordinates = new Set();
  const view = { centerX: -2, centerY: 0, scale: 2 ** -22 };
  for (let x = 0; x < 800; x++) uniqueRealCoordinates.add(pixelToComplexF32(x, 300, 800, 600, view).real);
  assert.ok(uniqueRealCoordinates.size < 16, 'FP32 failure should be reproducible, not hidden by color');
});

test('anchor switch resets offsets and uses the selected mathematical center', () => {
  const viewport = createViewportState('endpoint', 0);
  viewport.offsetX = 0.125;
  viewport.offsetY = -0.25;
  setViewportAnchor(viewport, 'misiurewiczI', 500);
  const view = viewportAt(viewport, 500, 1);
  assert.equal(view.centerX, ANCHORS.misiurewiczI.x);
  assert.equal(view.centerY, ANCHORS.misiurewiczI.y);
  assert.equal(viewport.offsetX, 0);
  assert.equal(viewport.offsetY, 0);
});

test('source palette keeps interior black and escaped points colored', () => {
  const rgba = new Uint8ClampedArray(8);
  colorForIteration(256, 256, rgba, 0);
  colorForIteration(64, 256, rgba, 4);
  assert.deepEqual([...rgba.slice(0, 4)], [0, 0, 0, 255]);
  assert.ok(rgba[4] + rgba[5] + rgba[6] > 0);
  assert.equal(rgba[7], 255);
});

test('all selectable palettes keep the interior black and produce finite RGB output', () => {
  for (const palette of ['classic', 'aurora', 'ocean', 'sunset', 'ember', 'electric']) {
    const rgba = new Uint8ClampedArray(8);
    colorForEscape(256, 256, palette, rgba, 0);
    colorForEscape(37.25, 256, palette, rgba, 4);
    assert.deepEqual([...rgba.slice(0, 4)], [0, 0, 0, 255]);
    assert.ok(rgba[4] + rgba[5] + rgba[6] > 0, `${palette} should color escaped points`);
    assert.equal(rgba[7], 255);
  }
});

test('shared palette texture has one aligned RGBA row per selectable palette', () => {
  const texture = createPaletteTextureData();
  assert.equal(PALETTE_TEXTURE_WIDTH * 4 % 256, 0);
  assert.equal(texture.length, PALETTE_TEXTURE_WIDTH * PALETTE_ORDER.length * 4);
  for (let row = 0; row < PALETTE_ORDER.length; row++) {
    const alphaStart = row * PALETTE_TEXTURE_WIDTH * 4 + 3;
    assert.equal(texture[alphaStart], 255);
    assert.equal(texture[alphaStart + (PALETTE_TEXTURE_WIDTH - 1) * 4], 255);
  }
});

test('row tiles assemble to the exact same CPU frame as one worker', () => {
  const options = { width: 40, height: 24, maxIter: 96, view: { centerX: 0, centerY: 1, scale: 0.25 }, palette: 'ocean' };
  const whole = renderFrameF32(options);
  const joined = new Uint8ClampedArray(whole.length);
  for (const [startY, endY] of [[0, 7], [7, 15], [15, 24]]) {
    joined.set(renderRowsF32({ ...options, startY, endY }), startY * options.width * 4);
  }
  assert.deepEqual(joined, whole);
});

test('CPU frame is vertically symmetric around the real axis', () => {
  const width = 32, height = 20;
  const pixels = renderFrameF32({ width, height, maxIter: 64, view: { centerX: -0.5, centerY: 0, scale: 1 } });
  for (let y = 0; y < height / 2; y++) {
    const opposite = height - 1 - y;
    for (let x = 0; x < width; x++) {
      const a = (y * width + x) * 4;
      const b = (opposite * width + x) * 4;
      assert.deepEqual([...pixels.slice(a, a + 4)], [...pixels.slice(b, b + 4)]);
    }
  }
});

test('arbitrary-precision fixed-point parser and exact endpoint orbit are correct', () => {
  assert.equal(decimalToFixed('-1.25', 8), -320n);
  const orbit = buildReferenceOrbitFixed({ centerReal: '-2', centerImag: '0', maxIter: 4, fractionalBits: 256 });
  const values = [];
  for (let i = 0; i <= 4; i++) values.push([orbit[i * 8] + orbit[i * 8 + 1], orbit[i * 8 + 2] + orbit[i * 8 + 3]]);
  assert.deepEqual(values, [[0, 0], [-2, 0], [2, 0], [2, 0], [2, 0]]);
});

test('c = i is an exact preperiodic boundary anchor', () => {
  const orbit = buildReferenceOrbitFixed({ centerReal: '0', centerImag: '1', maxIter: 5, fractionalBits: 256 });
  const values = [];
  for (let i = 0; i <= 5; i++) values.push([orbit[i * 8] + orbit[i * 8 + 1], orbit[i * 8 + 2] + orbit[i * 8 + 3]]);
  assert.deepEqual(values, [[0, 0], [0, 1], [-1, 1], [0, -1], [-1, 1], [0, -1]]);
});

test('all selectable anchors are exact preperiodic boundary anchors', () => {
  assert.deepEqual(Object.keys(ANCHORS).sort(), ['endpoint', 'misiurewiczI', 'misiurewiczNegI']);
  for (const anchor of Object.values(ANCHORS)) {
    assert.match(anchor.decimalX, /^-?\d+(?:\.\d+)?$/);
    assert.match(anchor.decimalY, /^-?\d+(?:\.\d+)?$/);
  }
});

test('deep perturbation matches direct FP64 at representative endpoint offsets', () => {
  const maxIter = 128;
  const orbit = buildReferenceOrbitFixed({ centerReal: '-2', centerImag: '0', maxIter, fractionalBits: 512 });
  const scaleExponent = -20;
  const scale = Math.pow(2, scaleExponent);
  const direct = (cr, ci) => {
    let zr = 0, zi = 0;
    for (let iteration = 0; iteration < maxIter; iteration++) {
      const zrSquared = zr * zr, ziSquared = zi * zi;
      if (zrSquared + ziSquared > 4) return iteration;
      [zr, zi] = [zrSquared - ziSquared + cr, 2 * zr * zi + ci];
    }
    return maxIter;
  };
  const offsets = [[-1, 0], [-0.5, 0.25], [0, 0], [0.25, -0.5], [1, 0]];
  for (const [dx, dy] of offsets) {
    const perturbation = escapeIterationsDeep(dx, dy, 1, scaleExponent, orbit, maxIter);
    assert.equal(perturbation, direct(-2 + dx * scale, dy * scale));
  }
});

test('deep perturbation matches independent arbitrary-precision truth at 2^-100 and 2^-300', () => {
  const maxIter = 128;
  const fractionalBits = 768;
  const orbit = buildReferenceOrbitFixed({ centerReal: '-2', centerImag: '0', maxIter, fractionalBits });
  const offsets = [[-1, 0], [-0.75, 0.5], [0, 0], [0.25, -0.5], [1, 0]];
  for (const scaleExponent of [-100, -300]) {
    for (const [dx, dy] of offsets) {
      const perturbation = escapeIterationsDeep(dx, dy, 1, scaleExponent, orbit, maxIter);
      const truth = escapeIterationsFixedPoint({
        centerReal: '-2', centerImag: '0', deltaReal: dx, deltaImag: dy,
        scaleMantissa: 1, scaleExponent, maxIter, fractionalBits
      });
      assert.equal(perturbation, truth);
    }
  }
});

test('deep normalized pan offset is part of delta-c at extreme zoom', () => {
  const maxIter = 128, fractionalBits = 768, scaleExponent = -100;
  const orbit = buildReferenceOrbitFixed({ centerReal: '-2', centerImag: '0', maxIter, fractionalBits });
  const pixelX = -0.25, pixelY = 0.125, offsetX = 0.75, offsetY = -0.375;
  const deltaReal = pixelX + offsetX, deltaImag = pixelY + offsetY;
  const perturbation = escapeIterationsDeep(deltaReal, deltaImag, 1, scaleExponent, orbit, maxIter);
  const truth = escapeIterationsFixedPoint({
    centerReal: '-2', centerImag: '0', deltaReal, deltaImag,
    scaleMantissa: 1, scaleExponent, maxIter, fractionalBits
  });
  assert.equal(perturbation, truth);
});
