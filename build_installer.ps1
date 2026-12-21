# Construit l'installateur Windows Baub LLM (dist\BaubLLM-Setup-<version>.exe) avec Inno Setup.
# Usage : .\build_installer.ps1            (reconstruit BaubLLM.exe puis l'installateur)
#         .\build_installer.ps1 -SkipExe   (reutilise dist\BaubLLM.exe deja construit)
param(
  [switch]$SkipExe
)
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

if (-not $SkipExe) {
  & ".\build_exe.ps1"
}

if (-not (Test-Path ".\dist\BaubLLM.exe")) {
  throw "dist\BaubLLM.exe introuvable : lancez build_exe.ps1 d'abord."
}

# Version lue dans app.py (source unique de verite)
$Match = Select-String -Path ".\app.py" -Pattern 'version="(\d+\.\d+\.\d+)"' | Select-Object -First 1
if (-not $Match) { throw 'Version introuvable dans app.py (version="x.y.z").' }
$AppVersion = $Match.Matches[0].Groups[1].Value

# Recherche de ISCC.exe (Inno Setup 6 ou 7)
$Candidates = @(
  $env:INNO_SETUP_HOME,
  (Join-Path $env:LOCALAPPDATA "baub-tools\InnoSetup6"),
  (Join-Path $env:LOCALAPPDATA "Programs\Inno Setup 6"),
  "C:\Program Files (x86)\Inno Setup 6",
  "C:\Program Files\Inno Setup 6",
  "C:\Program Files (x86)\Inno Setup 7",
  "C:\Program Files\Inno Setup 7"
) | Where-Object { $_ }

$Iscc = $null
foreach ($Dir in $Candidates) {
  $Candidate = Join-Path $Dir "ISCC.exe"
  if (Test-Path $Candidate) { $Iscc = $Candidate; break }
}
if (-not $Iscc) {
  $Cmd = Get-Command iscc -ErrorAction SilentlyContinue
  if ($Cmd) { $Iscc = $Cmd.Source }
}
if (-not $Iscc) {
  throw "ISCC.exe (Inno Setup) introuvable. Installez Inno Setup : https://jrsoftware.org/isdl.php (ou definissez INNO_SETUP_HOME)."
}
Write-Output "Inno Setup : $Iscc"

& $Iscc "/DAppVersion=$AppVersion" ".\installer\BaubLLM.iss"
if ($LASTEXITCODE -ne 0) { throw "La compilation Inno Setup a echoue." }

$Setup = ".\dist\BaubLLM-Setup-$AppVersion.exe"
if (-not (Test-Path $Setup)) { throw "Installateur introuvable apres compilation : $Setup" }
Write-Output "Installateur pret : $Setup"
