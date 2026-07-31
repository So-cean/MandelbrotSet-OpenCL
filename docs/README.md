# Browser demo

This directory is a static GitHub Pages application. No bundler or third-party runtime is required.

## Correctness model

The page has three precision choices:

- **Auto (default)**: starts with direct FP32 and switches both CPU and GPU to deep perturbation before one pixel becomes comparable to the FP32 ULP of the selected center.
- **Validated FP32**: CPU and GPU use the same direct Mandelbrot recurrence, the same pixel-center mapping, the same Y orientation, and the original repository color formula. The CPU uses `Math.fround()` to emulate FP32 operation boundaries; the GPU uses WGSL `f32`.
- **Validated deep perturbation**: a `BigInt` fixed-point implementation builds one arbitrary-precision reference orbit. CPU and GPU consume the same packed hi/lo orbit and run the same FP32-mantissa plus signed-binary-exponent perturbation recurrence.

Whenever the precision mode, anchor, iteration count, or pan offset changes, the browser renders a small offscreen GPU frame, reads it back, and compares it against the CPU implementation. The result is displayed in the **Correctness** status line.

The deep mode is not full arbitrary-precision arithmetic per pixel. Its reference orbit is arbitrary precision, while per-pixel perturbations use FP32 mantissas with a separate exponent. This preserves tiny scales efficiently, but extreme zoom still ultimately needs reference rebasing and glitch detection. Every selectable anchor is exact and preperiodic: `c = i`, `c = -i`, and `c = -2`. Parabolic tips such as `-1.25` and `0.25` are intentionally excluded: their escape time grows too quickly for a fixed-budget continuous renderer and requires a separate Fatou-coordinate/parabolic-renormalization path.

Coloring uses a continuous normalized escape value in both direct and perturbation modes. Aurora, Ocean Night, Sunset Dream, Ember Gold, Electric Bloom, and the classic polynomial palette are selectable. The artistic gradients are cyclic with matching dark endpoints and smooth interpolation, while set members remain black.

## Rendering quality and efficiency

- CPU and GPU sample the same cyclic 1024-entry RGBA palette LUT.
- WebGPU uses hardware linear texture filtering instead of constructing and branching over palette arrays in every fragment.
- CPU workers avoid per-pixel color-array allocations and directly sample the cached LUT.
- Uniform upload storage is reused between frames to reduce JavaScript allocation and garbage collection.
- The WebGPU fragment path writes directly to the presentation canvas, without an intermediate full-resolution texture copy.

The live FPS remains completion-based: the next frame is scheduled after `queue.onSubmittedWorkDone()`, so the demo does not inflate FPS by filling the GPU command queue with unfinished frames.

## Runtime architecture

```text
app.js
├── viewport.js                 shared zoom, pan, anchor and pixel mapping
├── scheduler.js                independent CPU/GPU continuous loops
├── cpu-backend.js              configurable 1/2/4/8/auto worker pool
│   └── cpu-worker.js           row-tile worker
│       ├── cpu-core.js         validated direct FP32
│       └── precision/deep-core.js
├── gpu-backend.js
│   ├── shaders/mandelbrot-f32.wgsl
│   ├── shaders/mandelbrot-deep.wgsl
│   └── shaders/color-palettes.wgsl
└── precision/fixed-point.js    arbitrary-precision reference orbit
```

CPU and GPU loops are independent: faster computation produces more completed frames. There is no `requestAnimationFrame()` FPS cap in the compute loops. The resource budget uses measured work duration to insert an idle interval; it is a workload duty-cycle limit, not a promised Windows Task Manager utilization percentage.

Pan values are normalized coordinates multiplied by the current zoom scale. This representation is used identically by the direct and perturbation paths, so it remains meaningful after ordinary absolute floating-point center offsets would collapse.

## Run and test

From the repository root:

```powershell
npm test
npm run serve
```

Then open <http://localhost:8080/> in a current Chrome or Edge browser.

For a separate Windows Chrome test process that requests the high-performance GPU, run the server first and then:

```powershell
npm run chrome:gpu
```

The script uses a separate temporary Chrome profile and `--force-high-performance-gpu`. The page must still report `nvidia` before the result is treated as a 4060 Ti benchmark.

Resolutions up to 3840×2160 use the selected dimensions as the real canvas backing resolution, not only as a CSS display size.

## GitHub Pages

Pushes to `main` run the test suite and deploy `docs/` through `.github/workflows/pages.yml`. In repository settings, set **Pages → Build and deployment → Source** to **GitHub Actions** once if it is not already selected.

The page requests `powerPreference: "high-performance"`, but browser WebGPU cannot enumerate or select a GPU by model. Always check the displayed adapter. On Windows, assign Chrome or Edge to **High performance** under **Settings → System → Display → Graphics**, then restart the browser.
