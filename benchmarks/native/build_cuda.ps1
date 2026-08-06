param(
    [string]$CondaEnvironment = "mandelbrot-cuda",
    [string]$GpuArchitecture = "sm_89"
)

$ErrorActionPreference = "Stop"
$conda = (Get-Command conda -ErrorAction Stop).Source
$environmentList = (& $conda env list --json | ConvertFrom-Json).envs
$cudaRoot = $environmentList | Where-Object { (Split-Path $_ -Leaf) -eq $CondaEnvironment } | Select-Object -First 1
if (-not $cudaRoot) {
    throw "Conda environment '$CondaEnvironment' was not found."
}

$nvcc = Join-Path $cudaRoot "Library\bin\nvcc.exe"
$vswhere = Join-Path ${env:ProgramFiles(x86)} "Microsoft Visual Studio\Installer\vswhere.exe"
if (-not (Test-Path -LiteralPath $nvcc)) { throw "nvcc was not found at $nvcc" }
if (-not (Test-Path -LiteralPath $vswhere)) { throw "vswhere was not found; install Visual Studio C++ Build Tools." }

$visualStudio = & $vswhere -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
if (-not $visualStudio) { throw "Visual Studio C++ Build Tools were not found." }
$developerShell = Join-Path $visualStudio "Common7\Tools\VsDevCmd.bat"

$source = Join-Path $PSScriptRoot "cuda_benchmark.cu"
$output = Join-Path $PSScriptRoot "cuda_benchmark.exe"
$compile = "call `"$developerShell`" -arch=x64 && `"$nvcc`" -O3 -std=c++17 -lineinfo -arch=$GpuArchitecture -o `"$output`" `"$source`""
& cmd.exe /d /c $compile
if ($LASTEXITCODE -ne 0) { throw "nvcc failed with exit code $LASTEXITCODE" }
Write-Host "Built $output"
