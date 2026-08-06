# Nsight Compute analysis — RTX 4060 Ti — 2026-08-06

## Profile target

- tool: NVIDIA Nsight Compute 2025.4.1
- kernel: `mandelbrot_kernel`
- resolution: 3840×2160
- launch: 32,400 blocks × 256 threads = 8,294,400 threads
- block shape: 16×16
- maximum iterations: 256
- precision: FP32

## Key metrics

| Metric | Value | Interpretation |
|---|---:|---|
| Kernel duration under profiler | 369.73 µs | Replay/profiler timing; use CUDA Events for standalone latency |
| Compute (SM) throughput | 93.08% | Kernel is compute-bound while active |
| DRAM throughput | 17.66% | Device memory bandwidth is not the bottleneck |
| Memory throughput | 50.54 GB/s | Low relative to RTX 4060 Ti bandwidth |
| Theoretical occupancy | 100% | 256-thread blocks and 20 registers/thread permit full theoretical occupancy |
| Achieved occupancy | 83.10% | Remaining gap is consistent with workload/warp imbalance |
| Active threads per warp | 29.19 / 32 | Escape-time divergence leaves most lanes active on average |
| Not-predicated-off threads | 27.22 / 32 | Predication and control flow reduce useful lanes modestly |
| Branch efficiency | 98.75% | Branching is measurable but not the primary bottleneck for this viewport |
| Eligible warps per scheduler | 5.49 | Scheduler generally has latency-hiding work available |
| Issued warps per scheduler | 0.94 | Close to one warp issued per scheduler cycle |
| Executed IPC active | 3.76 inst/cycle | High issue utilization while SMs are active |
| Registers per thread | 20 | No severe register-pressure occupancy limit |
| Static/dynamic shared memory | 0 B | Kernel does not rely on shared-memory tiling |

## Interpretation

The Windows Task Manager utilization graph is not a reliable proxy for this short kernel's instantaneous compute occupancy. Nsight reports 93.08% SM throughput during the selected 4K launch while DRAM reaches only 17.66%, so the kernel is compute-bound rather than starved by memory or failing to use the GPU.

Nsight counted 11,220,780 fused and 43,415,814 non-fused FP32 instructions. Its instruction rule estimates a 19.85% local optimization opportunity if suitable multiply/add pairs can be converted to fused operations; this is a profiler estimate, not a guaranteed end-to-end speedup. Any explicit-FMA version must be benchmarked together with checksum/pixel-difference validation because contraction changes FP32 rounding near the Mandelbrot boundary.

The full exported metric table is stored in `nsight-details.csv`. The binary `.ncu-rep` is intentionally excluded from Git because it is tool-version-specific and can be regenerated with `profile_cuda.ps1`.
