$ErrorActionPreference = 'Stop'

$chromeCandidates = @(
  "$env:ProgramFiles\Google\Chrome\Application\chrome.exe",
  "${env:ProgramFiles(x86)}\Google\Chrome\Application\chrome.exe",
  "$env:LOCALAPPDATA\Google\Chrome\Application\chrome.exe"
)
$chrome = $chromeCandidates | Where-Object { Test-Path -LiteralPath $_ } | Select-Object -First 1
if (-not $chrome) {
  throw 'Google Chrome was not found. Install Chrome or enable chrome://flags/#force-high-performance-gpu manually.'
}

# A separate profile is required; an already-running Chrome process otherwise
# ignores new GPU process switches and reuses its existing adapter.
$profile = Join-Path $env:TEMP 'mandelbrot-webgpu-high-performance-profile'
New-Item -ItemType Directory -Force -Path $profile | Out-Null

Start-Process -FilePath $chrome -ArgumentList @(
  '--force-high-performance-gpu',
  "--user-data-dir=$profile",
  '--new-window',
  'http://127.0.0.1:8080/'
)

Write-Host 'Chrome started with the high-performance GPU preference.'
Write-Host 'Confirm that the page reports Vendor: nvidia before benchmarking.'
