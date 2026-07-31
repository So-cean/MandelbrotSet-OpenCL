import { ANCHORS, DEFAULTS, VALIDATION_SIZE } from './js/config.js?v=preperiodic-anchors-1';
import { renderFrameF32, compareRgba } from './js/cpu-core.js?v=palette-lut-1';
import { CpuBackend } from './js/cpu-backend.js?v=multi-worker-2';
import { WebGpuBackend } from './js/gpu-backend.js?v=palette-lut-1';
import { buildReferenceOrbitFixed, recommendedReferenceBits } from './js/precision/fixed-point.js';
import { renderFrameDeep } from './js/precision/deep-core.js?v=palette-lut-1';
import { ContinuousLoop, FpsCounter } from './js/scheduler.js?v=2';
import { createViewportState, freezeViewport, precisionForView, resetViewport, resumeViewport, setViewportAnchor, viewportAt } from './js/viewport.js?v=pause-fix-1';

const $ = id => document.getElementById(id);
const cpuCanvas = $('cpuCanvas');
const gpuCanvas = $('gpuCanvas');
const cpuContext = cpuCanvas.getContext('2d');
const cpuBackend = new CpuBackend();
const gpuBackend = new WebGpuBackend(gpuCanvas);
const viewport = createViewportState(DEFAULTS.anchorKey);
const cpuFps = new FpsCounter();
const gpuFps = new FpsCounter();
const debugZoom = Number(new URLSearchParams(location.search).get('zoomExp'));
const referenceCache = new Map();

const state = {
  width: DEFAULTS.width,
  height: DEFAULTS.height,
  maxIter: DEFAULTS.maxIter,
  budget: DEFAULTS.budget,
  precision: DEFAULTS.precision,
  palette: DEFAULTS.palette,
  cpuWorkers: DEFAULTS.cpuWorkers,
  version: 0,
  running: true,
  cpuEnabled: true,
  gpuEnabled: true,
  gpuReady: false,
  referenceOrbit: null,
  referenceBits: 0,
  referenceKey: '',
  gpuReferenceKey: '',
  cpuDisplayedZoom: 0,
  gpuDisplayedZoom: 0,
  cpuDisplayedPrecision: 'fp32',
  gpuDisplayedPrecision: 'fp32'
};

if (Number.isFinite(debugZoom)) viewport.baseLog2Scale = debugZoom;

function currentView(now = performance.now()) {
  return viewportAt(viewport, state.running ? now : viewport.zoomStartMs, DEFAULTS.zoomOctavesPerSecond);
}

function parseResolution() {
  return $('resolution').value.split('x').map(Number);
}

function resizeCanvases() {
  cpuCanvas.width = state.width;
  cpuCanvas.height = state.height;
  gpuCanvas.width = state.width;
  gpuCanvas.height = state.height;
  const ratio = `${state.width} / ${state.height}`;
  cpuCanvas.style.aspectRatio = ratio;
  gpuCanvas.style.aspectRatio = ratio;
}

function configureCpu() {
  cpuBackend.configure({
    version: state.version,
    width: state.width,
    height: state.height,
    maxIter: state.maxIter,
    precision: state.precision,
    palette: state.palette,
    workerCount: state.cpuWorkers,
    referenceOrbit: state.precision !== 'fp32' ? state.referenceOrbit : null
  });
}

function updateLoopState() {
  cpuLoop.setBudget(state.budget);
  gpuLoop.setBudget(state.budget);
  if (state.running && state.cpuEnabled) cpuLoop.start(); else cpuLoop.stop();
  if (state.running && state.gpuEnabled && state.gpuReady) gpuLoop.start(); else gpuLoop.stop();
}

const cpuLoop = new ContinuousLoop(async () => {
  const version = state.version;
  const view = currentView();
  const effectivePrecision = precisionForView(state.precision, view, state.width, state.height);
  const result = await cpuBackend.render(view, effectivePrecision, state.palette);
  return { ...result, requestedVersion: version, effectivePrecision };
}, result => {
  if (result.version !== state.version || result.requestedVersion !== state.version) return;
  const pixels = new Uint8ClampedArray(result.buffer);
  cpuContext.putImageData(new ImageData(pixels, result.width, result.height), 0, 0);
  state.cpuDisplayedZoom = result.log2Scale;
  state.cpuDisplayedPrecision = result.effectivePrecision;
  cpuFps.push();
});

const gpuLoop = new ContinuousLoop(async () => {
  const version = state.version;
  const view = currentView();
  const effectivePrecision = precisionForView(state.precision, view, state.width, state.height);
  const result = await gpuBackend.render(view, state.width, state.height, state.maxIter, effectivePrecision, state.palette);
  return { ...result, version, effectivePrecision };
}, result => {
  if (result.version !== state.version) return;
  state.gpuDisplayedZoom = result.log2Scale;
  state.gpuDisplayedPrecision = result.effectivePrecision;
  gpuFps.push();
});

async function validateBaseline() {
  if (!state.gpuReady) return;
  const validationVersion = state.version;
  $('validationStatus').textContent = `Correctness: validating CPU/GPU ${state.precision.toUpperCase()}…`;
  const wasGpuRunning = gpuLoop.running;
  gpuLoop.stop();
  const anchor = ANCHORS[viewport.anchorKey];
  try {
    const validationIterations = Math.min(state.maxIter, state.precision === 'fp32' ? 256 : 128);
    const exponents = state.precision === 'fp32' ? [0, -8, -16] : [-8, -40, -100, -300];
    let mismatchedPixels = 0, pixelCount = 0, maxChannelError = 0;
    for (const validationExponent of exponents) {
      const view = {
        centerX: anchor.x,
        centerY: anchor.y,
        offsetX: viewport.offsetX,
        offsetY: viewport.offsetY,
        scale: Math.pow(2, validationExponent),
        scaleMantissa: 1,
        scaleExponent: validationExponent,
        log2Scale: validationExponent
      };
      const effectivePrecision = precisionForView(state.precision, view, VALIDATION_SIZE.width, VALIDATION_SIZE.height);
      const expected = effectivePrecision === 'deep'
        ? renderFrameDeep({ ...VALIDATION_SIZE, maxIter: validationIterations, view, referenceOrbit: state.referenceOrbit, palette: state.palette })
        : renderFrameF32({ ...VALIDATION_SIZE, maxIter: validationIterations, view, palette: state.palette });
      const actual = await gpuBackend.readFrame(view, VALIDATION_SIZE.width, VALIDATION_SIZE.height, validationIterations, effectivePrecision, state.palette);
      if (validationVersion !== state.version) return;
      const comparison = compareRgba(actual, expected, 3);
      mismatchedPixels += comparison.mismatchedPixels;
      pixelCount += comparison.pixelCount;
      maxChannelError = Math.max(maxChannelError, comparison.maxChannelError);
    }
    const mismatchRatio = mismatchedPixels / pixelCount;
    const percent = (mismatchRatio * 100).toFixed(2);
    const passed = mismatchRatio <= 0.01;
    const scales = exponents.map(exponent => `2^${exponent}`).join(', ');
    $('validationStatus').textContent = passed
      ? `Correctness: ${state.precision.toUpperCase()} aligned at ${scales} · ${percent}% differing pixels`
      : `Correctness warning: ${percent}% differing pixels · max channel error ${maxChannelError}`;
    $('validationStatus').dataset.result = passed ? 'pass' : 'fail';
  } catch (error) {
    $('validationStatus').textContent = `Correctness validation failed: ${error.message}`;
    $('validationStatus').dataset.result = 'fail';
  } finally {
    if (validationVersion === state.version && wasGpuRunning && state.running && state.gpuEnabled) gpuLoop.start();
  }
}

async function applyConfiguration({ resetZoom = false, validate = true } = {}) {
  state.version++;
  [state.width, state.height] = parseResolution();
  state.maxIter = Number($('iterations').value);
  state.precision = $('precision').value;
  state.palette = $('palette').value;
  state.cpuWorkers = $('cpuWorkers').value;
  if (state.precision !== 'fp32') {
    const anchor = ANCHORS[viewport.anchorKey];
    state.referenceBits = recommendedReferenceBits(-4096, state.maxIter);
    const referenceKey = `${viewport.anchorKey}:${state.maxIter}:${state.referenceBits}`;
    if (!referenceCache.has(referenceKey)) {
      $('validationStatus').textContent = 'Correctness: building arbitrary-precision reference orbit…';
      referenceCache.set(referenceKey, buildReferenceOrbitFixed({
        centerReal: anchor.decimalX,
        centerImag: anchor.decimalY,
        maxIter: state.maxIter,
        fractionalBits: state.referenceBits
      }));
    }
    state.referenceOrbit = referenceCache.get(referenceKey);
    state.referenceKey = referenceKey;
    if (state.gpuReady && state.gpuReferenceKey !== referenceKey) {
      gpuBackend.configureDeep(state.referenceOrbit);
      state.gpuReferenceKey = referenceKey;
    }
  } else {
    state.referenceBits = 0;
  }
  if (resetZoom) {
    resetViewport(viewport);
    if (Number.isFinite(debugZoom)) viewport.baseLog2Scale = debugZoom;
  }
  state.cpuDisplayedZoom = viewport.baseLog2Scale;
  state.gpuDisplayedZoom = viewport.baseLog2Scale;
  state.cpuDisplayedPrecision = state.precision === 'deep' ? 'deep' : 'fp32';
  state.gpuDisplayedPrecision = state.cpuDisplayedPrecision;
  cpuLoop.stop();
  gpuLoop.stop();
  cpuFps.reset();
  gpuFps.reset();
  resizeCanvases();
  configureCpu();
  if (validate) await validateBaseline();
  updateLoopState();
}

function updateStats() {
  const pixels = (state.width * state.height).toLocaleString();
  $('cpuFps').textContent = state.cpuEnabled ? `${cpuFps.value()} FPS` : '— disabled';
  $('gpuFps').textContent = state.gpuEnabled ? `${gpuFps.value()} FPS` : '— disabled';
  $('cpuTitle').textContent = `CPU · ${cpuBackend.workerCount()} Web Worker${cpuBackend.workerCount() === 1 ? '' : 's'}`;
  $('cpuMeta').textContent = state.cpuEnabled
    ? `${state.cpuDisplayedPrecision === 'deep' ? `Deep perturbation · ${state.referenceBits}-bit reference` : 'FP32 direct'} · ${state.palette} · ${state.width}×${state.height} · ${pixels} pixels/frame · zoom 2^${state.cpuDisplayedZoom.toFixed(1)}`
    : 'CPU rendering paused';
  $('gpuMeta').textContent = state.gpuEnabled
    ? `${state.gpuDisplayedPrecision === 'deep' ? 'Exponent FP32 perturbation WGSL' : 'FP32 direct WGSL'} · ${state.palette} · ${pixels} pixels/frame · zoom 2^${state.gpuDisplayedZoom.toFixed(1)}`
    : 'GPU rendering paused';
  const liveView = currentView();
  const recommendedPrecision = precisionForView('auto', liveView, state.width, state.height);
  $('precisionStatus').textContent = state.precision === 'fp32' && recommendedPrecision === 'deep'
    ? 'Precision warning: forced FP32 coordinates are collapsing; choose Auto or Deep'
    : `Precision: ${state.precision === 'auto' ? `Auto → ${recommendedPrecision.toUpperCase()}` : state.precision.toUpperCase()}`;
  $('precisionStatus').dataset.result = state.precision === 'fp32' && recommendedPrecision === 'deep' ? 'fail' : 'pass';
  const anchorMessages = {
    misiurewiczI: 'Anchor: exact preperiodic boundary point; recommended for continuous zoom',
    misiurewiczNegI: 'Anchor: exact mirrored preperiodic boundary point',
    endpoint: 'Anchor: exact preperiodic boundary endpoint; useful precision test but locally simple'
  };
  $('anchorStatus').textContent = anchorMessages[viewport.anchorKey];
  setTimeout(updateStats, 250);
}

$('resolution').addEventListener('change', () => applyConfiguration({ validate: true }));
$('iterations').addEventListener('change', () => applyConfiguration());
$('iterations').addEventListener('input', event => { $('iterationsValue').textContent = event.target.value; });
$('budget').addEventListener('input', event => {
  state.budget = Number(event.target.value);
  $('budgetValue').textContent = `${state.budget}%`;
  updateLoopState();
});
$('anchor').addEventListener('change', async event => {
  setViewportAnchor(viewport, event.target.value);
  $('offsetX').value = '0';
  $('offsetY').value = '0';
  if (Number.isFinite(debugZoom)) viewport.baseLog2Scale = debugZoom;
  await applyConfiguration({ validate: true });
});
$('offsetX').addEventListener('change', async event => {
  viewport.offsetX = Number.isFinite(Number(event.target.value)) ? Number(event.target.value) : 0;
  await applyConfiguration({ validate: true });
});
$('offsetY').addEventListener('change', async event => {
  viewport.offsetY = Number.isFinite(Number(event.target.value)) ? Number(event.target.value) : 0;
  await applyConfiguration({ validate: true });
});
$('precision').addEventListener('change', () => applyConfiguration({ resetZoom: true }));
$('palette').addEventListener('change', () => applyConfiguration({ validate: true }));
$('cpuWorkers').addEventListener('change', () => applyConfiguration({ validate: false }));
$('cpuEnabled').addEventListener('change', event => { state.cpuEnabled = event.target.checked; updateLoopState(); });
$('gpuEnabled').addEventListener('change', event => { state.gpuEnabled = event.target.checked; updateLoopState(); });
$('pause').addEventListener('click', () => {
  const now = performance.now();
  if (state.running) {
    freezeViewport(viewport, now, DEFAULTS.zoomOctavesPerSecond);
    state.running = false;
  } else {
    resumeViewport(viewport, now);
    state.running = true;
  }
  $('pause').textContent = state.running ? 'Pause' : 'Resume';
  updateLoopState();
});
$('reset').addEventListener('click', () => {
  $('offsetX').value = '0';
  $('offsetY').value = '0';
  applyConfiguration({ resetZoom: true });
});

async function start() {
  try {
    const info = await gpuBackend.initialize();
    state.gpuReady = true;
    const adapterName = info.description || info.device || 'browser-selected adapter';
    const adapterDetails = [info.vendor, info.architecture].filter(Boolean).join(' · ');
    $('device').textContent = `Device: ${adapterName}${adapterDetails ? ` · ${adapterDetails}` : ''}`;
    $('webgpuStatus').textContent = 'WebGPU: ready';
  } catch (error) {
    state.gpuReady = false;
    $('webgpuStatus').textContent = 'WebGPU: unavailable';
    $('gpuMeta').textContent = error.message;
  }
  await applyConfiguration({ resetZoom: true });
  updateStats();
}

start();
