# Start Helium Studio on Windows: http://127.0.0.1:8000   (double-click "Helium Studio.bat")
#
# The first run sets everything up inside this folder: Python and its packages, FluidSynth and
# the sampled instruments. Later runs only start the server. The switches of run.sh work here
# too: HELIUM_NO_BROWSER, HELIUM_NO_FETCH, HOST, PORT.
$ErrorActionPreference = "Stop"
Set-Location -LiteralPath $PSScriptRoot
$env:PYTHONUTF8 = "1"
$python = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"
$ready = Join-Path $PSScriptRoot ".venv\helium-ready"

function Stop-Setup($text) { Write-Host "`n$text" -ForegroundColor Yellow; exit 1 }

$address = if ($env:HOST) { $env:HOST } else { "127.0.0.1" }
$port = if ($env:PORT) { $env:PORT } else { "8000" }
$url = "http://${address}:$port"

try {
  $running = (Invoke-RestMethod "$url/api/health" -TimeoutSec 2).ok
} catch { $running = $false }
if ($running) {
  Write-Host "Helium Studio is already running: $url"
  if (-not $env:HELIUM_NO_BROWSER) { Start-Process $url }
  exit 0
}

if (-not (Test-Path -LiteralPath $ready)) {
  if ($env:PROCESSOR_ARCHITECTURE -eq "ARM64" -or $env:PROCESSOR_ARCHITEW6432 -eq "ARM64") {
    Stop-Setup "Windows on ARM is not supported yet: Pedalboard, which does the effects, has no build for it."
  }
  if (-not (Test-Path "$env:SystemRoot\System32\msvcp140.dll")) {
    Stop-Setup "Microsoft's Visual C++ runtime is missing. Install it, then start Helium Studio again:`n  https://aka.ms/vs/17/release/vc_redist.x64.exe"
  }
  $uv = (Get-Command uv -ErrorAction SilentlyContinue).Source
  if (-not $uv) {
    $env:UV_INSTALL_DIR = Join-Path $PSScriptRoot ".uv"
    $env:UV_NO_MODIFY_PATH = "1"
    $uv = Join-Path $env:UV_INSTALL_DIR "uv.exe"
    if (-not (Test-Path -LiteralPath $uv)) {
      Write-Host "Fetching uv, which installs Python (one time)..."
      powershell -NoProfile -ExecutionPolicy Bypass -Command "irm https://astral.sh/uv/install.ps1 | iex"
      if (-not (Test-Path -LiteralPath $uv)) { Stop-Setup "uv could not be installed. Check the internet connection and start again." }
    }
  }
  Write-Host "Setting up the Python environment (one time, a few minutes)..."
  if (-not (Test-Path -LiteralPath $python)) {
    & $uv venv --python 3.11 --python-preference only-managed .venv
    if ($LASTEXITCODE) { Stop-Setup "The Python environment could not be created (see above)." }
  }
  & $uv pip install --python $python -r backend\requirements.lock
  if ($LASTEXITCODE) { Stop-Setup "The Python packages could not be installed (see above). Starting again resumes." }
  New-Item -ItemType File -Path $ready | Out-Null
}

$built = Test-Path "frontend\dist\index.html"
$stale = $false
if ($built -and (Test-Path ".git")) {                       # a git clone that was updated: the built UI may be older than its source
  $when = (Get-Item "frontend\dist\index.html").LastWriteTime
  $newer = Get-ChildItem "frontend\src", "frontend\index.html", "frontend\package.json" -Recurse -File | Where-Object { $_.LastWriteTime -gt $when }
  if ($newer) {
    if (Get-Command npm -ErrorAction SilentlyContinue) { $stale = $true }
    else { Write-Host "Note: the UI is from an older version. Install Node.js (https://nodejs.org) to have it rebuilt." }
  }
}
if ((-not $built) -or $stale) {
  if (-not (Get-Command npm -ErrorAction SilentlyContinue)) {
    Stop-Setup "This copy has no built UI. Download the zip from the Releases page, which includes it:`n  https://github.com/erayd176/helium-studio/releases`nOr install Node.js 20.19 or newer (https://nodejs.org) and start again."
  }
  Write-Host $(if ($stale) { "Building the UI again, it has changed..." } else { "Building the UI (one time)..." })
  Push-Location frontend
  $tool = if (Get-Command pnpm -ErrorAction SilentlyContinue) { "pnpm" } else { "npm" }
  & "$tool.cmd" install
  if (-not $LASTEXITCODE) { & "$tool.cmd" run build }
  $failed = $LASTEXITCODE
  Pop-Location
  if ($failed) {
    if (-not (Test-Path "frontend\dist\index.html")) { Stop-Setup "The UI could not be built (see above)." }
    Write-Host "The UI could not be built (see above). Starting with the older one."
  }
}

if (-not $env:HELIUM_NO_FETCH) {
  if (-not (Test-Path "assets\bin\fluidsynth\libfluidsynth-3.dll")) {
    Write-Host "Fetching FluidSynth (one time)..."
    & $python -m scripts.fetch_fluidsynth
    if ($LASTEXITCODE) { Write-Host "Could not fetch it now. The synthesised sounds work without; it is tried again at the next start." }
  }
  if (-not (Test-Path "assets\soundfonts\*.sf2")) {
    Write-Host "Fetching the sampled instruments (one time)..."
    & $python -m scripts.fetch_sounds generaluser
    if ($LASTEXITCODE) { Write-Host "Could not fetch them now. The synthesised sounds work without; it is tried again at the next start." }
  }
}

if (-not (Test-Path "backend\.env")) {
  Copy-Item "backend\.env.example" "backend\.env"
  Write-Host "Created backend\.env. To talk to Helium, paste a model key into the start screen; everything else works without."
}

if (-not $env:HELIUM_NO_BROWSER) {
  $wait = "foreach (`$i in 1..180) { try { Invoke-RestMethod '$url/api/health' -TimeoutSec 2 | Out-Null; Start-Process '$url'; break } catch { Start-Sleep 1 } }"
  Start-Process powershell -WindowStyle Hidden -ArgumentList "-NoProfile", "-Command", "`"$wait`""
}
Write-Host "Starting Helium Studio on $url  (keep this window open; Ctrl+C stops it)"
& $python -m backend.main
exit $LASTEXITCODE
