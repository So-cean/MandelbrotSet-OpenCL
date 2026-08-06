$ErrorActionPreference = "Stop"
$vswhere = Join-Path ${env:ProgramFiles(x86)} "Microsoft Visual Studio\Installer\vswhere.exe"
if (-not (Test-Path -LiteralPath $vswhere)) { throw "vswhere was not found; install Visual Studio C++ Build Tools." }

$visualStudio = & $vswhere -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
if (-not $visualStudio) { throw "Visual Studio C++ Build Tools were not found." }
$developerShell = Join-Path $visualStudio "Common7\Tools\VsDevCmd.bat"
$source = Join-Path $PSScriptRoot "cpu_scaling_benchmark.cpp"
$output = Join-Path $PSScriptRoot "cpu_scaling_benchmark.exe"
$object = Join-Path $PSScriptRoot "cpu_scaling_benchmark.obj"
$compile = "call `"$developerShell`" -arch=x64 && cl.exe /nologo /O2 /EHsc /std:c++20 /arch:AVX2 /fp:precise `"$source`" /Fo:`"$object`" /Fe:`"$output`""
& cmd.exe /d /c $compile
if ($LASTEXITCODE -ne 0) { throw "MSVC failed with exit code $LASTEXITCODE" }
Write-Host "Built $output"
