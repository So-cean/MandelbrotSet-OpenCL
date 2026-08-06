$ErrorActionPreference = "Stop"
$ncu = Get-ChildItem "C:\Program Files\NVIDIA Corporation" -Filter ncu.exe -Recurse -ErrorAction Stop |
    Sort-Object FullName -Descending |
    Select-Object -First 1 -ExpandProperty FullName
if (-not $ncu) { throw "Nsight Compute CLI (ncu.exe) was not found." }

$executable = Join-Path $PSScriptRoot "cuda_benchmark.exe"
if (-not (Test-Path -LiteralPath $executable)) { throw "Build cuda_benchmark.exe before profiling." }
$resultDirectory = Join-Path $PSScriptRoot "results"
$report = Join-Path $resultDirectory "rtx4060ti-mandelbrot-4k"
$consoleLog = Join-Path $resultDirectory "nsight-console.txt"

# With one measured frame, each resolution launches 10 warm-up kernels and one
# measured kernel. Skipping 22 launches selects the first 4K kernel exactly.
& $ncu `
    --launch-skip 22 `
    --launch-count 1 `
    --section LaunchStats `
    --section Occupancy `
    --section SpeedOfLight `
    --section WarpStateStats `
    --section SourceCounters `
    --section ComputeWorkloadAnalysis `
    --section InstructionStats `
    --section SchedulerStats `
    --section MemoryWorkloadAnalysis `
    --force-overwrite `
    -o $report `
    $executable 1 2>&1 | Tee-Object -FilePath $consoleLog
if ($LASTEXITCODE -ne 0) { throw "Nsight Compute failed with exit code $LASTEXITCODE" }
