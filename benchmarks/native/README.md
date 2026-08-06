# Native CPU/GPU benchmark

CUDA 与 OpenCL benchmark 使用相同的确定性 FP32 Mandelbrot workload：

- center：`c = 0 + 1i`
- scale：`0.25`
- maximum iterations：`256`
- block/workgroup：`16 × 16`
- resolutions：`1280×720`、`1920×1080`、`3840×2160`
- warm-up：10 frames
- measurement：100 frames
- output：每个像素一个 `uint32` iteration count

只使用设备 event 统计 Mandelbrot kernel。设备枚举、内存分配、OpenCL 运行时编译、初始化和最终 checksum 回读不计入 kernel time。程序另外输出 host 侧 enqueue-to-completion wall time。

## OpenCL

Python launcher 只使用标准库 `ctypes` 调用 Windows 系统 OpenCL loader，并优先选择名称中包含 `NVIDIA` 的 GPU：

```powershell
python benchmarks/native/opencl_benchmark.py --frames 100
```

可以覆盖分辨率和迭代上限：

```powershell
python benchmarks/native/opencl_benchmark.py `
  --iterations 512 `
  --resolutions 1920x1080 3840x2160
```

OpenCL 时间来自启用了 `CL_QUEUE_PROFILING_ENABLE` 的 queue，以及 event 的 `CL_PROFILING_COMMAND_START/END`。

## CUDA environment on Windows

本次测试使用独立 Conda 环境：

```powershell
conda create -y -n mandelbrot-cuda -c nvidia `
  cuda-nvcc=13.0.88 cuda-cudart-dev=13.0.96
```

`nvcc` 在 Windows 上仍需要 MSVC host compiler。若未安装，可补充 Visual Studio 2022 C++ Build Tools：

```powershell
winget install --id Microsoft.VisualStudio.2022.BuildTools -e `
  --accept-package-agreements --accept-source-agreements `
  --override "--wait --quiet --add Microsoft.VisualStudio.Workload.VCTools --includeRecommended --norestart"
```

## CUDA build and run

构建脚本会定位指定 Conda 环境中的 `nvcc` 和 Visual Studio 中的 `VsDevCmd.bat`。默认目标是 RTX 4060 Ti 对应的 `sm_89`：

```powershell
.\benchmarks\native\build_cuda.ps1
.\benchmarks\native\cuda_benchmark.exe 100
```

其他 GPU 可以传入对应架构：

```powershell
.\benchmarks\native\build_cuda.ps1 -GpuArchitecture sm_86
```

也可以在已初始化的 Visual Studio Developer PowerShell 中手动编译：

```powershell
nvcc -O3 -std=c++17 -lineinfo -arch=sm_89 `
  -o benchmarks/native/cuda_benchmark.exe `
  benchmarks/native/cuda_benchmark.cu
```

CUDA 时间来自同一 stream 上、包围单次 kernel launch 的 CUDA Events。每帧等待 stop event 完成后再记录时间，不把异步 launch 提交速度误认为 kernel 执行速度。

## Interpreting output

- `kernel_ms`：100 个样本的设备执行时间均值；
- `median_ms` / `p95_ms`：中位数与 P95；
- `wall_ms`：主机 enqueue 到设备完成的平均 wall time；
- `fps`：由 kernel mean 推导的等效吞吐，不是显示 FPS；
- `Mpixel/s`：每秒处理的像素数；
- `Giter/s`：由实际 iteration checksum 推导的十亿迭代每秒；
- `avg_iter` / `checksum`：用于确认 workload 与回归结果。

不要直接比较 center、scale、iteration limit、precision、编译选项或同步规则不同的结果。

## CPU thread scaling

CPU benchmark 使用持久的 C++20 worker threads 和 4-row dynamic tiles。线程在整个 benchmark case 中复用，因此每帧计时不包含 thread creation：

```powershell
.\benchmarks\native\build_cpu.ps1
.\benchmarks\native\cpu_scaling_benchmark.exe 30 5
```

参数依次是 measured frames 和 warm-up frames。程序测试不超过当前硬件逻辑线程数的 `1/2/4/8/16/20/28` workers，并输出 median/P95、FPS、相对单线程 speedup、parallel efficiency、Giter/s 和 checksum。

## Nsight Compute

安装 Nsight Compute：

```powershell
winget install --id Nvidia.Nsight.Compute -e
```

先构建 CUDA benchmark，然后从管理员 PowerShell 运行：

```powershell
.\benchmarks\native\build_cuda.ps1
.\benchmarks\native\profile_cuda.ps1
```

脚本跳过前 22 个 720p/1080p launch，只 profile 第一个 4K kernel，并采集 SpeedOfLight、Occupancy、WarpStateStats、SourceCounters、ComputeWorkloadAnalysis、InstructionStats、SchedulerStats 和 MemoryWorkloadAnalysis。若出现 `ERR_NVGPUCTRPERM`，需要管理员运行，或按照 NVIDIA 文档显式开放 GPU performance counter 权限。
